"""Compiled GPU/CPU fast path for 1D time-series pipelines (``ts1d.window_norm_aug``).

Executes batched 1D windowing (with aligned per-step label/mask slicing), ``NanFill``,
``InstanceNorm1D`` / ``FittedOp`` (``ZScoreScaler``, ``PercentileScaler``) / ``Normalize``,
and 1D augmentations (``GaussianNoise``, ``RandomScale``, ``ChannelMask``, ``TimeMask``)
vectorized on CPU or CUDA, with optional ``torch.compile`` fusion and exact reference equivalence.

Exposes :class:`FastPathEntry` descriptors in :data:`TIMESERIES_FAST_ENTRIES` for direct
registration into the two-site ``FAST`` registry as well as standalone execution via
``PlanLoader`` / ``apply_batch``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..transforms._paths import get_path, set_path
from ..transforms.audio import TimeMask
from ..transforms.combinators import Compose, _batch_size_of, _extract_params_tree, _shapes_from_batch
from ..transforms.ops import Normalize, Op, PercentileScaler, ZScoreScaler, _reshape_channel_stat
from ..transforms.timeseries import (
    ChannelMask,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    Pad1D,
    RandomCrop1D,
    RandomScale,
    _apply_band_mask,
    _ffill_along_last,
    _pad_1d_tensor,
    _resolve_channel_axis,
    _resolve_time_axis,
    _stateless_randn,
    _stateless_uniform,
)


_TS1D_WINDOW_OPS = (RandomCrop1D, Pad1D)
_TS1D_CLEAN_NORM_OPS = (NanFill, InstanceNorm1D, ZScoreScaler, PercentileScaler, Normalize)
_TS1D_AUG_OPS = (GaussianNoise, RandomScale, ChannelMask, TimeMask)
_TS1D_ALLOWED_OPS = (*_TS1D_WINDOW_OPS, *_TS1D_CLEAN_NORM_OPS, *_TS1D_AUG_OPS)

_COMPILED_CACHE: dict[tuple, Callable] = {}


@dataclass(frozen=True)
class FastPathEntry:
    """Self-describing Site-2 fast-path descriptor for wiring into the ``FAST`` registry."""

    name: str
    stage: str
    modality: str
    devices: tuple[str, ...]
    matcher: Callable[[Any], Any | None]
    runner: Callable[..., Any]
    compile_supported: bool = True


@dataclass(frozen=True)
class WindowNormAugSpec:
    """Matched static plan for ``ts1d.window_norm_aug``."""

    name: str
    ops: tuple[Op, ...]
    primary_source: str
    aligned_keys: tuple[str, ...]
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    signature: tuple


def _unwrap_compose(pipeline: Any) -> Compose | None:
    if hasattr(pipeline, "transform") and not isinstance(pipeline, (Op, Compose)):
        pipeline = pipeline.transform
    if isinstance(pipeline, Compose):
        return pipeline
    if isinstance(pipeline, Op):
        return Compose(pipeline)
    return None


def match_window_norm_aug(pipeline: Any) -> WindowNormAugSpec | None:
    """Match a ``Compose`` or ``Op`` against the ``ts1d.window_norm_aug`` fast path."""
    comp = _unwrap_compose(pipeline)
    if comp is None or not comp.ops:
        return None
    if not all(isinstance(op, _TS1D_ALLOWED_OPS) for op in comp.ops):
        return None
    # Require at least one 1D time-series-specific op so pure 2D image Normalize/FittedOp stays distinct.
    has_ts1d_op = any(
        isinstance(op, (RandomCrop1D, Pad1D, NanFill, InstanceNorm1D, GaussianNoise, RandomScale, ChannelMask))
        for op in comp.ops
    )
    if not has_ts1d_op:
        return None

    primary = comp.ops[0].sources[0]
    aligned: list[str] = []
    for op in comp.ops:
        if isinstance(op, _TS1D_WINDOW_OPS) and len(op.sources) > 1:
            for s in op.sources[1:]:
                if s not in aligned:
                    aligned.append(s)

    return WindowNormAugSpec(
        name="ts1d.window_norm_aug",
        ops=tuple(comp.ops),
        primary_source=primary,
        aligned_keys=tuple(aligned),
        sources=comp.sources,
        targets=comp.targets,
        signature=comp.signature(),
    )


def _maybe_compile(fn: Callable, cache_key: tuple, *, use_compile: bool) -> Callable:
    if not use_compile:
        return fn
    cached = _COMPILED_CACHE.get(cache_key)
    if cached is not None:
        return cached
    import torch

    if not hasattr(torch, "compile"):
        return fn
    try:
        compiled = torch.compile(fn)
    except Exception:
        _COMPILED_CACHE[cache_key] = fn
        return fn

    def _safe_compiled(*args, **kwargs):
        try:
            return compiled(*args, **kwargs)
        except Exception:
            # Environments without Python dev headers / C++ toolchain or Triton fall back cleanly to eager.
            _COMPILED_CACHE[cache_key] = fn
            return fn(*args, **kwargs)

    _COMPILED_CACHE[cache_key] = _safe_compiled
    return _safe_compiled


def _batch_crop1d_kernel(xs, starts_t, length: int, batch_t_ax: int, pad_mode: str, pad_value: float | int):
    import torch

    t_len = xs.shape[batch_t_ax]
    if t_len < length:
        return _pad_1d_tensor(xs, 0, length - t_len, batch_t_ax, pad_mode, pad_value)
    b = xs.shape[0]
    offs = torch.arange(length, dtype=torch.long, device=xs.device)
    idx = starts_t.unsqueeze(1) + offs.unsqueeze(0)
    view_shape = [1] * xs.ndim
    view_shape[0] = b
    view_shape[batch_t_ax] = length
    expand_shape = list(xs.shape)
    expand_shape[batch_t_ax] = length
    return torch.gather(xs, dim=batch_t_ax, index=idx.view(*view_shape).expand(*expand_shape))


def _batch_nanfill_kernel(xs, strategy: str, value: float, batch_t_ax: int):
    import torch

    if not xs.is_floating_point():
        return xs
    if strategy == "constant":
        return torch.where(torch.isnan(xs), torch.tensor(value, dtype=xs.dtype, device=xs.device), xs)
    if strategy == "mean":
        valid = ~torch.isnan(xs)
        count = valid.sum(dim=batch_t_ax, keepdim=True)
        safe = torch.where(valid, xs, torch.zeros_like(xs))
        mean = safe.sum(dim=batch_t_ax, keepdim=True) / count.clamp_min(1).to(dtype=xs.dtype)
        fill = torch.where(count > 0, mean, torch.tensor(value, dtype=xs.dtype, device=xs.device))
        return torch.where(valid, xs, fill.expand_as(xs))
    if strategy == "ffill":
        return _ffill_along_last(xs.movedim(batch_t_ax, -1), value).movedim(-1, batch_t_ax)
    return _ffill_along_last(xs.movedim(batch_t_ax, -1).flip(-1), value).flip(-1).movedim(-1, batch_t_ax)


def _batch_instance_norm_kernel(xs, eps: float, batch_t_ax: int, weight_t, bias_t):
    import torch

    y = xs if xs.is_floating_point() else xs.float()
    mean = y.mean(dim=batch_t_ax, keepdim=True)
    var = ((y - mean) ** 2).mean(dim=batch_t_ax, keepdim=True)
    out = (y - mean) * torch.rsqrt(var + eps)
    if weight_t is not None:
        out = out * weight_t
    if bias_t is not None:
        out = out + bias_t
    return out


def _batch_zscore_kernel(xs, mean_t, scale_t):
    y = xs if xs.is_floating_point() else xs.float()
    return (y - mean_t) / scale_t


def _batch_percentile_kernel(xs, q_low_t, scale_t, lo_out: float, span: float, clip: bool):
    y = xs if xs.is_floating_point() else xs.float()
    out = (y - q_low_t) / scale_t * span + lo_out
    return out.clamp(lo_out, lo_out + span) if clip else out


def _batch_noise_kernel(xs, sig_t, seed_t):
    y = xs if xs.is_floating_point() else xs.float()
    noise = _stateless_randn(tuple(y.shape), seed_t, device=y.device, dtype=y.dtype)
    return y + noise * sig_t


def _run_op_tensor_fast(
    op: Op,
    xs,
    p: dict[str, Any],
    *,
    key: str | None = None,
    use_compile: bool = False,
):
    import torch

    device = xs.device
    dev_tag = device.type

    if isinstance(op, RandomCrop1D):
        batch_t_ax = _resolve_time_axis(xs.ndim, op._time_axis_for(key), batched=True)
        t_len = xs.shape[batch_t_ax]
        starts = p["start"]
        if t_len < op.length and not np.all(starts == 0):
            return op.apply_batch_tensor(xs, p, key=key)
        if t_len >= op.length and (np.any(starts < 0) or np.any(starts + op.length > t_len)):
            return op.apply_batch_tensor(xs, p, key=key)
        starts_t = torch.as_tensor(starts, dtype=torch.long, device=device)
        pad_val = op._pad_value_for(key)
        fn = _maybe_compile(
            _batch_crop1d_kernel,
            ("crop1d", dev_tag, xs.ndim, batch_t_ax, op.length, op.pad_mode),
            use_compile=use_compile,
        )
        return fn(xs, starts_t, op.length, batch_t_ax, op.pad_mode, pad_val)

    if isinstance(op, Pad1D):
        batch_t_ax = _resolve_time_axis(xs.ndim, op._time_axis_for(key), batched=True)
        pl, pr = op._compute_pads(xs.shape[batch_t_ax])
        if pl == 0 and pr == 0:
            return xs
        return _pad_1d_tensor(xs, pl, pr, batch_t_ax, op.mode, op._value_for(key))

    if isinstance(op, NanFill):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        fn = _maybe_compile(
            _batch_nanfill_kernel,
            ("nanfill", dev_tag, xs.ndim, batch_t_ax, op.strategy),
            use_compile=use_compile,
        )
        return fn(xs, op.strategy, op.value, batch_t_ax)

    if isinstance(op, InstanceNorm1D):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        c_ax = _resolve_channel_axis(xs.ndim, op.channel_axis, op.time_axis, batched=True)
        weight_t = None
        bias_t = None
        if op.weight is not None:
            if isinstance(op.weight, (int, float)):
                weight_t = torch.tensor(float(op.weight), dtype=y_dtype, device=device)
            else:
                sh = [1] * xs.ndim
                if c_ax is not None:
                    sh[c_ax] = len(op.weight)
                weight_t = torch.tensor(op.weight, dtype=y_dtype, device=device).view(*sh)
        if op.bias is not None:
            if isinstance(op.bias, (int, float)):
                bias_t = torch.tensor(float(op.bias), dtype=y_dtype, device=device)
            else:
                sh = [1] * xs.ndim
                if c_ax is not None:
                    sh[c_ax] = len(op.bias)
                bias_t = torch.tensor(op.bias, dtype=y_dtype, device=device).view(*sh)
        fn = _maybe_compile(
            _batch_instance_norm_kernel,
            ("instnorm1d", dev_tag, xs.ndim, batch_t_ax, weight_t is not None, bias_t is not None),
            use_compile=use_compile,
        )
        return fn(xs, op.eps, batch_t_ax, weight_t, bias_t)

    if isinstance(op, ZScoreScaler):
        op._require_fitted()
        assert op.mean_ is not None and op.scale_ is not None
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        m_np = _reshape_channel_stat(op.mean_, tuple(xs.shape), op.channel_axis, batched=True)
        s_np = _reshape_channel_stat(op.scale_, tuple(xs.shape), op.channel_axis, batched=True)
        m_t = torch.as_tensor(m_np, dtype=y_dtype, device=device)
        s_t = torch.as_tensor(s_np, dtype=y_dtype, device=device)
        fn = _maybe_compile(_batch_zscore_kernel, ("zscore", dev_tag, xs.ndim), use_compile=use_compile)
        return fn(xs, m_t, s_t)

    if isinstance(op, PercentileScaler):
        op._require_fitted()
        assert op.q_low_ is not None and op.scale_ is not None
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        ql_np = _reshape_channel_stat(op.q_low_, tuple(xs.shape), op.channel_axis, batched=True)
        sc_np = _reshape_channel_stat(op.scale_, tuple(xs.shape), op.channel_axis, batched=True)
        ql_t = torch.as_tensor(ql_np, dtype=y_dtype, device=device)
        sc_t = torch.as_tensor(sc_np, dtype=y_dtype, device=device)
        lo_out, hi_out = op.out_range
        fn = _maybe_compile(
            _batch_percentile_kernel, ("percentile", dev_tag, xs.ndim, op.clip), use_compile=use_compile
        )
        return fn(xs, ql_t, sc_t, lo_out, hi_out - lo_out, op.clip)

    if isinstance(op, Normalize):
        return op.apply_batch_tensor(xs, p, key=key)

    if isinstance(op, GaussianNoise):
        stds = p["std"]
        if not np.any(stds != 0.0):
            return xs if xs.is_floating_point() else xs.float()
        y_dtype = xs.dtype if xs.is_floating_point() else torch.float32
        sig_t = torch.as_tensor(stds, dtype=y_dtype, device=device).view(xs.shape[0], *([1] * (xs.ndim - 1)))
        seed_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        fn = _maybe_compile(_batch_noise_kernel, ("gnoise", dev_tag, xs.ndim), use_compile=use_compile)
        return fn(xs, sig_t, seed_t)

    if isinstance(op, RandomScale):
        y = xs if xs.is_floating_point() else xs.float()
        if not op.per_channel:
            facs = p["factor"]
            if not np.any(facs != 1.0):
                return y
            ft = torch.as_tensor(facs, dtype=y.dtype, device=device).view(y.shape[0], *([1] * (y.ndim - 1)))
            return y * ft
        active = p["apply"]
        if not np.any(active):
            return y
        b = y.shape[0]
        c_ax = _resolve_channel_axis(y.ndim, op.channel_axis, op.time_axis, batched=True)
        c_len = 1 if c_ax is None else y.shape[c_ax]
        seed_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        u = _stateless_uniform((b, c_len), seed_t, device=device, dtype=y.dtype)
        fac_t = op.scale[0] + u * (op.scale[1] - op.scale[0])
        act_t = torch.as_tensor(active, device=device, dtype=torch.bool).unsqueeze(1)
        fac_t = torch.where(act_t, fac_t, torch.ones_like(fac_t))
        sh = [1] * y.ndim
        sh[0] = b
        if c_ax is not None:
            sh[c_ax] = c_len
        return y * fac_t.view(*sh)

    if isinstance(op, ChannelMask):
        c_ax = _resolve_channel_axis(xs.ndim, op.channel_axis, op.time_axis, batched=True)
        if c_ax is None or op.max_channels == 0:
            return xs
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[c_ax])
        return _apply_band_mask(xs, starts, widths, p["apply"], c_ax, op.mask_value)

    if isinstance(op, TimeMask):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[batch_t_ax])
        return _apply_band_mask(xs, starts, widths, p["apply"], batch_t_ax, op.mask_value)

    return op.apply_batch_tensor(xs, p, key=key)


def window_norm_aug(
    batch: Any,
    pipeline_or_spec: Any,
    params: list[dict[str, Any]] | dict[str, Any] | None = None,
    *,
    rng: np.random.Generator | None = None,
    compile: bool = False,
    record_params: bool = False,
) -> Any:
    """Execute ``ts1d.window_norm_aug`` on a batched tensor dict or raw batched tensor (CPU or CUDA).

    Handles aligned per-step label/mask slicing when ``RandomCrop1D`` or ``Pad1D`` shares keys such as
    ``source=["series", "label"]``, preserves integer label dtypes, and matches reference ``Compose.apply``
    within ``atol=1e-5`` for identical drawn ``params``.
    """
    spec = (
        pipeline_or_spec
        if isinstance(pipeline_or_spec, WindowNormAugSpec)
        else match_window_norm_aug(pipeline_or_spec)
    )
    if spec is None:
        raise ValueError(f"Pipeline {pipeline_or_spec!r} does not match ts1d.window_norm_aug")

    comp = Compose(*spec.ops)
    if isinstance(batch, Mapping):
        n = _batch_size_of(batch)
        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            params = comp.draw(rng, _shapes_from_batch(comp, batch))
        op_params = [params] if isinstance(params, dict) else list(params)
        out = dict(batch)
        for op, p in zip(spec.ops, op_params):
            for src, tgt in zip(op.sources, op.targets):
                val = get_path(out, src)
                res = _run_op_tensor_fast(op, val, p, key=src, use_compile=compile)
                out = set_path(out, tgt, res)
        if record_params:
            out["_params"] = [_extract_params_tree(comp, op_params, i) for i in range(n)]
        return out

    # Raw batched tensor
    if params is None:
        rng = np.random.default_rng() if rng is None else rng
        shapes = spec.ops[0]._batch_shapes(batch)
        params = comp.draw(rng, shapes)
    op_params = [params] if isinstance(params, dict) else list(params)
    cur = batch
    for op, p in zip(spec.ops, op_params):
        cur = _run_op_tensor_fast(op, cur, p, use_compile=compile)
    return cur


def _run_entry(
    batch: Any, spec: WindowNormAugSpec, params: Any, *, compile: bool = False, record_params: bool = False
):
    return window_norm_aug(batch, spec, params, compile=compile, record_params=record_params)


TIMESERIES_FAST_ENTRIES: tuple[FastPathEntry, ...] = (
    FastPathEntry(
        name="ts1d.window_norm_aug",
        stage="view",
        modality="ts1d",
        devices=("cuda", "cpu"),
        matcher=match_window_norm_aug,
        runner=_run_entry,
        compile_supported=True,
    ),
)


def match_timeseries_fast_path(pipeline: Any) -> tuple[FastPathEntry, WindowNormAugSpec] | None:
    """Return ``(entry, spec)`` if ``pipeline`` matches a registered 1D time-series fast path, else ``None``."""
    for entry in TIMESERIES_FAST_ENTRIES:
        spec = entry.matcher(pipeline)
        if spec is not None:
            return entry, spec
    return None


def run_timeseries_fast_path(
    batch: Any,
    pipeline_or_spec: Any,
    params: Any = None,
    *,
    rng: np.random.Generator | None = None,
    compile: bool = False,
    record_params: bool = False,
) -> Any:
    """Dispatch a matched 1D time-series fast path on a batched dict or tensor."""
    return window_norm_aug(
        batch,
        pipeline_or_spec,
        params,
        rng=rng,
        compile=compile,
        record_params=record_params,
    )


__all__ = [
    "TIMESERIES_FAST_ENTRIES",
    "FastPathEntry",
    "WindowNormAugSpec",
    "match_timeseries_fast_path",
    "match_window_norm_aug",
    "run_timeseries_fast_path",
    "window_norm_aug",
]
