"""Compiled / vectorized CPU & GPU fast path for 1D token pipelines (``text.tokens_window_mask``).

Fuses batched 1D token windowing / truncate-pad (with aligned shared keys and optional ``attention_mask``)
and BERT MLM (``TokenMask``) or T5/UL2 contiguous span masking (``SpanMask``) into single-pass vectorized
PyTorch kernels on CPU or CUDA with optional ``torch.compile`` fusion and bitwise-exact reference equivalence.

Exposes :class:`FastPathEntry` descriptors in :data:`TEXT_FAST_ENTRIES` for direct registration into the
two-site ``FAST`` registry as well as standalone execution via ``CompiledPipeline.apply_batch``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..transforms._paths import get_path, set_path
from ..transforms.combinators import Compose, _batch_size_of, _extract_params_tree, _shapes_from_batch
from ..transforms.ops import Op
from ..transforms.text import (
    SpanMask,
    TokenMask,
    TokenWindow,
    TruncatePad1D,
    _make_attention_mask_batch,
    _span_mask_core,
    _token_mask_core,
)
from ..transforms.timeseries import _pad_1d_tensor, _resolve_time_axis
from .timeseries import FastPathEntry


_TEXT_WINDOW_OPS = (TokenWindow, TruncatePad1D)
_TEXT_MASK_OPS = (TokenMask, SpanMask)
_TEXT_ALLOWED_OPS = (*_TEXT_WINDOW_OPS, *_TEXT_MASK_OPS)

_COMPILED_CACHE: dict[tuple, Callable] = {}


@dataclass(frozen=True)
class TokensWindowMaskSpec:
    """Matched static plan for ``text.tokens_window_mask``."""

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


def match_tokens_window_mask(pipeline: Any) -> TokensWindowMaskSpec | None:
    """Match a ``Compose`` or ``Op`` against the ``text.tokens_window_mask`` fast path."""
    comp = _unwrap_compose(pipeline)
    if comp is None or not comp.ops:
        return None
    if not all(isinstance(op, _TEXT_ALLOWED_OPS) for op in comp.ops):
        return None

    primary = comp.ops[0].sources[0]
    aligned: list[str] = []
    for op in comp.ops:
        if isinstance(op, _TEXT_WINDOW_OPS) and len(op.sources) > 1:
            for s in op.sources[1:]:
                if s not in aligned:
                    aligned.append(s)

    return TokensWindowMaskSpec(
        name="text.tokens_window_mask",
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
            _COMPILED_CACHE[cache_key] = fn
            return fn(*args, **kwargs)

    _COMPILED_CACHE[cache_key] = _safe_compiled
    return _safe_compiled


def _batch_token_window_kernel(xs, starts_t, length: int, batch_t_ax: int, pad_side: str, pad_value: int | float):
    import torch

    t_len = xs.shape[batch_t_ax]
    if t_len < length:
        pad_amt = length - t_len
        pl, pr = (pad_amt, 0) if pad_side == "left" else (0, pad_amt)
        return _pad_1d_tensor(xs, pl, pr, batch_t_ax, "constant", pad_value)
    b = xs.shape[0]
    offs = torch.arange(length, dtype=torch.long, device=xs.device)
    idx = starts_t.unsqueeze(1) + offs.unsqueeze(0)
    view_shape = [1] * xs.ndim
    view_shape[0] = b
    view_shape[batch_t_ax] = length
    expand_shape = list(xs.shape)
    expand_shape[batch_t_ax] = length
    return torch.gather(xs, dim=batch_t_ax, index=idx.view(*view_shape).expand(*expand_shape))


def _batch_truncate_pad_kernel(
    xs, length: int, batch_t_ax: int, truncate_side: str, pad_side: str, pad_value: int | float
):
    t_len = xs.shape[batch_t_ax]
    if t_len >= length:
        start = 0 if truncate_side == "right" else (t_len - length)
        return xs.narrow(batch_t_ax, start, length)
    pad_amt = length - t_len
    pl, pr = (pad_amt, 0) if pad_side == "left" else (0, pad_amt)
    return _pad_1d_tensor(xs, pl, pr, batch_t_ax, "constant", pad_value)


def _batch_token_mask_kernel(
    xs,
    seeds_t,
    mask_ratio: float,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
    special_ids: tuple[int, ...],
):
    return _token_mask_core(
        xs,
        seeds_t,
        mask_ratio=mask_ratio,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
        special_ids=special_ids,
    )


def _batch_span_mask_kernel(
    xs,
    seeds_t,
    p_start: float,
    q_geom: float,
    max_span_length: int | None,
    mask_ratio: float,
    mask_token_id: int,
    vocab_size: int | None,
    replace_probs: tuple[float, float, float],
    ignore_index: int,
    special_ids: tuple[int, ...],
    seq_axis: int,
):
    return _span_mask_core(
        xs,
        seeds_t,
        p_start=p_start,
        q_geom=q_geom,
        max_span_length=max_span_length,
        mask_ratio=mask_ratio,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        replace_probs=replace_probs,
        ignore_index=ignore_index,
        special_ids=special_ids,
        seq_axis=seq_axis,
    )


def _run_op_fast(
    op: Op,
    xs,
    p: dict[str, Any],
    *,
    key: str | None = None,
    use_compile: bool = False,
) -> tuple[Any, tuple[Any, ...]]:
    """Run one text/token op on a batched tensor, returning ``(out_tensor, extra_outputs)`` in one pass."""
    import torch

    device = xs.device
    dev_tag = device.type

    if isinstance(op, TokenWindow):
        batch_t_ax = _resolve_time_axis(xs.ndim, op._time_axis_for(key), batched=True)
        t_len = xs.shape[batch_t_ax]
        starts = p["start"]
        if (t_len < op.length and not np.all(starts == 0)) or (
            t_len >= op.length and (np.any(starts < 0) or np.any(starts + op.length > t_len))
        ):
            out = op.apply_batch_tensor(xs, p, key=key)
        else:
            starts_t = torch.as_tensor(starts, dtype=torch.long, device=device)
            fn = _maybe_compile(
                _batch_token_window_kernel,
                ("token_window", dev_tag, xs.ndim, batch_t_ax, op.length, op.pad_side),
                use_compile=use_compile,
            )
            out = fn(xs, starts_t, op.length, batch_t_ax, op.pad_side, op._pad_value_for(key))
        extras: tuple[Any, ...] = ()
        if op.attention_mask_target is not None and (key is None or key == op.sources[0]):
            valid_lens = np.full(xs.shape[0], min(int(t_len), op.length), dtype=np.int64)
            lead_mid = tuple(xs.shape[1:batch_t_ax])
            extras = (
                _make_attention_mask_batch(valid_lens, op.length, op.pad_side, lead_mid=lead_mid, device=device),
            )
        return out, extras

    if isinstance(op, TruncatePad1D):
        batch_t_ax = _resolve_time_axis(xs.ndim, op._time_axis_for(key), batched=True)
        t_len = xs.shape[batch_t_ax]
        fn = _maybe_compile(
            _batch_truncate_pad_kernel,
            ("truncate_pad1d", dev_tag, xs.ndim, batch_t_ax, op.length, op.truncate_side, op.pad_side),
            use_compile=use_compile,
        )
        out = fn(xs, op.length, batch_t_ax, op.truncate_side, op.pad_side, op._pad_value_for(key))
        extras = ()
        if op.attention_mask_target is not None and (key is None or key == op.sources[0]):
            valid_lens = np.full(xs.shape[0], min(int(t_len), op.length), dtype=np.int64)
            lead_mid = tuple(xs.shape[1:batch_t_ax])
            extras = (
                _make_attention_mask_batch(valid_lens, op.length, op.pad_side, lead_mid=lead_mid, device=device),
            )
        return out, extras

    if isinstance(op, TokenMask):
        seeds_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        fn = _maybe_compile(
            _batch_token_mask_kernel,
            ("token_mask", dev_tag, xs.ndim, op._replace_probs, op._all_special_ids),
            use_compile=use_compile,
        )
        masked, labels, selected = fn(
            xs,
            seeds_t,
            op.mask_ratio,
            op.mask_token_id,
            op.vocab_size,
            op._replace_probs,
            op.ignore_index,
            op._all_special_ids,
        )
        extra_list = []
        if op.labels_target is not None:
            extra_list.append(labels)
        if op.mask_target is not None:
            extra_list.append(selected)
        return masked, tuple(extra_list)

    if isinstance(op, SpanMask):
        seq_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        seeds_t = torch.as_tensor(p["seed"], dtype=torch.int64, device=device)
        fn = _maybe_compile(
            _batch_span_mask_kernel,
            ("span_mask", dev_tag, xs.ndim, seq_ax, op._replace_probs, op._all_special_ids, op.max_span_length),
            use_compile=use_compile,
        )
        masked, labels, selected = fn(
            xs,
            seeds_t,
            op._p_start,
            op._q_geom,
            op.max_span_length,
            op.mask_ratio,
            op.mask_token_id,
            op.vocab_size,
            op._replace_probs,
            op.ignore_index,
            op._all_special_ids,
            seq_ax,
        )
        extra_list = []
        if op.labels_target is not None:
            extra_list.append(labels)
        if op.mask_target is not None:
            extra_list.append(selected)
        return masked, tuple(extra_list)

    return op.apply_batch_tensor(xs, p, key=key), ()


def tokens_window_mask(
    batch: Any,
    pipeline_or_spec: Any,
    params: list[dict[str, Any]] | dict[str, Any] | None = None,
    *,
    rng: np.random.Generator | None = None,
    compile: bool = False,
    record_params: bool = False,
) -> Any:
    """Execute ``text.tokens_window_mask`` on a batched tensor dict or raw batched tensor (CPU or CUDA).

    Handles 1D token windowing / truncate-pad (with aligned shared keys and optional ``attention_mask``)
    fused with single-pass ``TokenMask`` / ``SpanMask`` masking, matching reference ``Compose.apply``
    bitwise-identically for identical drawn ``params``.
    """
    spec = (
        pipeline_or_spec
        if isinstance(pipeline_or_spec, TokensWindowMaskSpec)
        else match_tokens_window_mask(pipeline_or_spec)
    )
    if spec is None:
        raise ValueError(f"Pipeline {pipeline_or_spec!r} does not match text.tokens_window_mask")

    comp = Compose(*spec.ops)
    if isinstance(batch, Mapping):
        n = _batch_size_of(batch)
        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            params = comp.draw(rng, _shapes_from_batch(comp, batch))
        op_params = [params] if isinstance(params, dict) else list(params)
        out = dict(batch)
        for op, p in zip(spec.ops, op_params):
            collected_extras: tuple[Any, ...] = ()
            for idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                val = get_path(out, src)
                res, extras = _run_op_fast(op, val, p, key=src, use_compile=compile)
                out = set_path(out, tgt, res)
                if idx == 0 and extras:
                    collected_extras = extras
            if op.extra_targets and collected_extras:
                for ek, ev in zip(op.extra_targets, collected_extras):
                    out = set_path(out, ek, ev)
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
        cur, _ = _run_op_fast(op, cur, p, use_compile=compile)
    return cur


def _run_entry(
    batch: Any, spec: TokensWindowMaskSpec, params: Any, *, compile: bool = False, record_params: bool = False
):
    return tokens_window_mask(batch, spec, params, compile=compile, record_params=record_params)


TEXT_FAST_ENTRIES: tuple[FastPathEntry, ...] = (
    FastPathEntry(
        name="text.tokens_window_mask",
        stage="view",
        modality="text",
        devices=("cuda", "cpu"),
        matcher=match_tokens_window_mask,
        runner=_run_entry,
        compile_supported=True,
    ),
)


def match_text_fast_path(pipeline: Any) -> tuple[FastPathEntry, TokensWindowMaskSpec] | None:
    """Return ``(entry, spec)`` if ``pipeline`` matches a registered text/token fast path, else ``None``."""
    for entry in TEXT_FAST_ENTRIES:
        spec = entry.matcher(pipeline)
        if spec is not None:
            return entry, spec
    return None


def run_text_fast_path(
    batch: Any,
    pipeline_or_spec: Any,
    params: Any = None,
    *,
    rng: np.random.Generator | None = None,
    compile: bool = False,
    record_params: bool = False,
) -> Any:
    """Dispatch a matched text/token fast path on a batched dict or tensor."""
    return tokens_window_mask(
        batch,
        pipeline_or_spec,
        params,
        rng=rng,
        compile=compile,
        record_params=record_params,
    )


__all__ = [
    "TEXT_FAST_ENTRIES",
    "TokensWindowMaskSpec",
    "match_text_fast_path",
    "match_tokens_window_mask",
    "run_text_fast_path",
    "tokens_window_mask",
]
