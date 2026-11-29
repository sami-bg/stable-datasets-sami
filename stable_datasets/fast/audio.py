"""Compiled GPU/CPU fast paths for audio pipelines (``audio.waveform_to_mel``, ``audio.raw_waveform``).

Implements two Site-2 vectorized PyTorch fast paths (eager + optional ``torch.compile``, GPU-native
cuFFT with CPU fallback and exact reference equivalence):
- ``audio.waveform_to_mel``: batched waveform windowing -> ``RandomGain``/``PolarityInvert``/``GaussianNoise``
  -> pure-PyTorch ``LogMelSpectrogram`` (cuFFT STFT + cached mel filterbank) -> ``TimeMask``/``FreqMask``.
- ``audio.raw_waveform``: batched waveform windowing -> fused ``RandomGain``/``PolarityInvert``/``GaussianNoise``
  (plus optional 1D cleaning/normalization ops).

Exposes :data:`AUDIO_FAST_ENTRIES` of :class:`~stable_datasets.fast.timeseries.FastPathEntry` descriptors
so they plug cleanly into the two-site ``FAST`` registry and work standalone via ``PlanLoader`` / ``apply_batch``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..transforms._paths import get_path, set_path
from ..transforms.audio import (
    FreqMask,
    LogMelSpectrogram,
    PolarityInvert,
    RandomGain,
    TimeMask,
    compute_log_mel_spectrogram,
)
from ..transforms.combinators import Compose, _batch_size_of, _extract_params_tree, _shapes_from_batch
from ..transforms.ops import Normalize, Op, PercentileScaler, ZScoreScaler
from ..transforms.timeseries import (
    ChannelMask,
    GaussianNoise,
    InstanceNorm1D,
    NanFill,
    Pad1D,
    RandomCrop1D,
    RandomScale,
    _apply_band_mask,
    _resolve_time_axis,
)
from .timeseries import FastPathEntry, _maybe_compile, _run_op_tensor_fast, _unwrap_compose


_AUDIO_WINDOW_OPS = (RandomCrop1D, Pad1D)
_AUDIO_WAVE_OPS = (RandomGain, PolarityInvert, GaussianNoise, RandomScale, NanFill, InstanceNorm1D, ChannelMask)
_AUDIO_SPEC_OPS = (TimeMask, FreqMask, Normalize, ZScoreScaler, PercentileScaler)
_AUDIO_RAW_ALLOWED = (*_AUDIO_WINDOW_OPS, *_AUDIO_WAVE_OPS, Normalize, ZScoreScaler, PercentileScaler)


@dataclass(frozen=True)
class WaveformToMelSpec:
    """Matched static plan for ``audio.waveform_to_mel``."""

    name: str
    ops: tuple[Op, ...]
    mel_index: int
    wave_source: str
    mel_target: str
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    signature: tuple


@dataclass(frozen=True)
class RawWaveformSpec:
    """Matched static plan for ``audio.raw_waveform``."""

    name: str
    ops: tuple[Op, ...]
    wave_source: str
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    signature: tuple


def match_waveform_to_mel(pipeline: Any) -> WaveformToMelSpec | None:
    """Match a pipeline to ``audio.waveform_to_mel``: optional window/wave aug -> ``LogMelSpectrogram`` -> SpecAugment."""
    comp = _unwrap_compose(pipeline)
    if comp is None or not comp.ops:
        return None
    mel_indices = [i for i, op in enumerate(comp.ops) if isinstance(op, LogMelSpectrogram)]
    if len(mel_indices) != 1:
        return None
    mel_idx = mel_indices[0]
    mel_op = comp.ops[mel_idx]
    assert isinstance(mel_op, LogMelSpectrogram)
    if len(mel_op.sources) != 1 or len(mel_op.targets) != 1:
        return None

    pre_ops = comp.ops[:mel_idx]
    post_ops = comp.ops[mel_idx + 1 :]
    if not all(isinstance(op, (*_AUDIO_WINDOW_OPS, *_AUDIO_WAVE_OPS)) for op in pre_ops):
        return None
    if not all(isinstance(op, _AUDIO_SPEC_OPS) for op in post_ops):
        return None

    wave_src = pre_ops[0].sources[0] if pre_ops else mel_op.sources[0]
    mel_tgt = mel_op.targets[0]
    return WaveformToMelSpec(
        name="audio.waveform_to_mel",
        ops=tuple(comp.ops),
        mel_index=mel_idx,
        wave_source=wave_src,
        mel_target=mel_tgt,
        sources=comp.sources,
        targets=comp.targets,
        signature=comp.signature(),
    )


def match_raw_waveform(pipeline: Any) -> RawWaveformSpec | None:
    """Match a pipeline to ``audio.raw_waveform``: optional windowing + waveform augmentations (no mel)."""
    comp = _unwrap_compose(pipeline)
    if comp is None or not comp.ops:
        return None
    if any(isinstance(op, LogMelSpectrogram) for op in comp.ops):
        return None
    if not all(isinstance(op, _AUDIO_RAW_ALLOWED) for op in comp.ops):
        return None
    # Match when pipeline has audio-specific ops (RandomGain / PolarityInvert) or targets "audio" with wave ops.
    has_audio_op = any(isinstance(op, (RandomGain, PolarityInvert)) for op in comp.ops)
    wave_src = comp.ops[0].sources[0]
    is_audio_key = wave_src == "audio" or wave_src.endswith(".audio")
    has_wave_work = any(isinstance(op, (RandomCrop1D, Pad1D, GaussianNoise)) for op in comp.ops)
    if not (has_audio_op or (is_audio_key and has_wave_work)):
        return None

    return RawWaveformSpec(
        name="audio.raw_waveform",
        ops=tuple(comp.ops),
        wave_source=wave_src,
        sources=comp.sources,
        targets=comp.targets,
        signature=comp.signature(),
    )


def _batch_gain_polarity_kernel(xs, scale_t):
    y = xs if xs.is_floating_point() else xs.float()
    return y * scale_t


def _batch_spec_mask_kernel(xs, mask_t, mask_value: float):
    import torch

    return torch.where(mask_t, torch.tensor(mask_value, dtype=xs.dtype, device=xs.device), xs)


def _run_audio_op_tensor_fast(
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

    if isinstance(op, RandomGain):
        y = xs if xs.is_floating_point() else xs.float()
        gains = p["gain"]
        if not np.any(gains != 1.0):
            return y
        gt = torch.as_tensor(gains, dtype=y.dtype, device=device).view(y.shape[0], *([1] * (y.ndim - 1)))
        fn = _maybe_compile(_batch_gain_polarity_kernel, ("gain", dev_tag, y.ndim), use_compile=use_compile)
        return fn(y, gt)

    if isinstance(op, PolarityInvert):
        inv = p["invert"]
        if not np.any(inv):
            return xs
        if np.all(inv):
            return -xs
        sign = np.where(inv, -1.0, 1.0).astype(np.float32)
        if xs.is_floating_point():
            st = torch.as_tensor(sign, dtype=xs.dtype, device=device).view(xs.shape[0], *([1] * (xs.ndim - 1)))
            fn = _maybe_compile(_batch_gain_polarity_kernel, ("pol", dev_tag, xs.ndim), use_compile=use_compile)
            return fn(xs, st)
        mask = torch.as_tensor(inv, dtype=torch.bool, device=device).view(xs.shape[0], *([1] * (xs.ndim - 1)))
        return torch.where(mask, -xs, xs)

    if isinstance(op, LogMelSpectrogram):
        assert op.hop_length is not None and op.win_length is not None and op.f_max is not None
        return compute_log_mel_spectrogram(
            xs,
            sample_rate=op.sample_rate,
            n_fft=op.n_fft,
            hop_length=op.hop_length,
            win_length=op.win_length,
            n_mels=op.n_mels,
            f_min=op.f_min,
            f_max=op.f_max,
            power=op.power,
            log_eps=op.log_eps,
            center=op.center,
            mel_scale=op.mel_scale,
            norm=op.norm,
            time_axis=op.time_axis,
            batched=True,
        )

    if isinstance(op, TimeMask):
        batch_t_ax = _resolve_time_axis(xs.ndim, op.time_axis, batched=True)
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[batch_t_ax])
        if not use_compile:
            return _apply_band_mask(xs, starts, widths, p["apply"], batch_t_ax, op.mask_value)
        if not np.any(p["apply"]):
            return xs
        L = xs.shape[batch_t_ax]
        b = xs.shape[0]
        pos = torch.arange(L, device=device, dtype=torch.int64).view(1, 1, L)
        st = torch.as_tensor(starts, device=device, dtype=torch.int64).unsqueeze(2)
        wd = torch.as_tensor(widths, device=device, dtype=torch.int64).unsqueeze(2)
        act = torch.as_tensor(p["apply"], device=device, dtype=torch.bool).view(b, 1)
        mask = ((pos >= st) & (pos < st + wd)).any(dim=1) & act
        sh = [1] * xs.ndim
        sh[0] = b
        sh[batch_t_ax] = L
        fn = _maybe_compile(_batch_spec_mask_kernel, ("tmask", dev_tag, xs.ndim, batch_t_ax), use_compile=True)
        return fn(xs, mask.view(*sh), op.mask_value)

    if isinstance(op, FreqMask):
        batch_f_ax = _resolve_time_axis(xs.ndim, op.freq_axis, batched=True)
        starts, widths = op._resolve_spans(p["u_width"], p["u_start"], xs.shape[batch_f_ax])
        if not use_compile:
            return _apply_band_mask(xs, starts, widths, p["apply"], batch_f_ax, op.mask_value)
        if not np.any(p["apply"]):
            return xs
        L = xs.shape[batch_f_ax]
        b = xs.shape[0]
        pos = torch.arange(L, device=device, dtype=torch.int64).view(1, 1, L)
        st = torch.as_tensor(starts, device=device, dtype=torch.int64).unsqueeze(2)
        wd = torch.as_tensor(widths, device=device, dtype=torch.int64).unsqueeze(2)
        act = torch.as_tensor(p["apply"], device=device, dtype=torch.bool).view(b, 1)
        mask = ((pos >= st) & (pos < st + wd)).any(dim=1) & act
        sh = [1] * xs.ndim
        sh[0] = b
        sh[batch_f_ax] = L
        fn = _maybe_compile(_batch_spec_mask_kernel, ("fmask", dev_tag, xs.ndim, batch_f_ax), use_compile=True)
        return fn(xs, mask.view(*sh), op.mask_value)

    return _run_op_tensor_fast(op, xs, p, key=key, use_compile=use_compile)


def _execute_audio_ops_fused(
    ops: tuple[Op, ...],
    op_params: list[dict[str, Any]],
    xs,
    *,
    key: str | None = None,
    use_compile: bool = False,
):
    """Execute a linear sequence of audio ops on a single batched tensor, fusing adjacent scalar gain/polarity/scale."""
    import torch

    cur = xs
    i = 0
    n_ops = len(ops)
    while i < n_ops:
        op = ops[i]
        # Fuse contiguous scalar multiplicative waveform ops (RandomGain, PolarityInvert, scalar RandomScale)
        if isinstance(op, (RandomGain, PolarityInvert)) or (isinstance(op, RandomScale) and not op.per_channel):
            combined = np.ones(cur.shape[0], dtype=np.float64)
            needs_float = False
            j = i
            while j < n_ops:
                cand = ops[j]
                pj = op_params[j]
                if isinstance(cand, RandomGain):
                    combined *= pj["gain"].astype(np.float64)
                    needs_float = True
                elif isinstance(cand, PolarityInvert):
                    combined *= np.where(pj["invert"], -1.0, 1.0)
                elif isinstance(cand, RandomScale) and not cand.per_channel:
                    combined *= pj["factor"].astype(np.float64)
                    needs_float = True
                else:
                    break
                j += 1
            if needs_float and not cur.is_floating_point():
                cur = cur.float()
            if np.any(combined != 1.0):
                if cur.is_floating_point():
                    st = torch.as_tensor(combined.astype(np.float32), dtype=cur.dtype, device=cur.device).view(
                        cur.shape[0], *([1] * (cur.ndim - 1))
                    )
                    fn = _maybe_compile(
                        _batch_gain_polarity_kernel,
                        ("fused_scale", cur.device.type, cur.ndim),
                        use_compile=use_compile,
                    )
                    cur = fn(cur, st)
                else:
                    # Only PolarityInvert on integer tensor
                    mask = torch.as_tensor(combined < 0.0, dtype=torch.bool, device=cur.device).view(
                        cur.shape[0], *([1] * (cur.ndim - 1))
                    )
                    cur = torch.where(mask, -cur, cur)
            i = j
            continue

        cur = _run_audio_op_tensor_fast(op, cur, op_params[i], key=key, use_compile=use_compile)
        i += 1
    return cur


def waveform_to_mel(
    batch: Any,
    pipeline_or_spec: Any,
    params: list[dict[str, Any]] | dict[str, Any] | None = None,
    *,
    rng: np.random.Generator | None = None,
    compile: bool = False,
    record_params: bool = False,
) -> Any:
    """Execute ``audio.waveform_to_mel`` on a batched dict or batched waveform tensor (CPU or CUDA).

    Matches reference ``Compose.apply`` within ``atol=1e-5`` when given identical drawn ``params``.
    """
    spec = (
        pipeline_or_spec
        if isinstance(pipeline_or_spec, WaveformToMelSpec)
        else match_waveform_to_mel(pipeline_or_spec)
    )
    if spec is None:
        raise ValueError(f"Pipeline {pipeline_or_spec!r} does not match audio.waveform_to_mel")

    comp = Compose(*spec.ops)
    if isinstance(batch, Mapping):
        n = _batch_size_of(batch)
        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            params = comp.draw(rng, _shapes_from_batch(comp, batch))
        op_params = [params] if isinstance(params, dict) else list(params)
        out = dict(batch)

        # Check if pre-mel ops all share one stream (fast linear fused path) or have multi-key targets.
        pre_ops = spec.ops[: spec.mel_index]
        mel_op = spec.ops[spec.mel_index]
        post_ops = spec.ops[spec.mel_index + 1 :]

        single_pre_stream = all(
            len(op.sources) == 1 and op.sources[0] == op.targets[0] == spec.wave_source for op in pre_ops
        )
        if single_pre_stream and pre_ops:
            wav = _execute_audio_ops_fused(
                pre_ops,
                op_params[: spec.mel_index],
                get_path(out, spec.wave_source),
                key=spec.wave_source,
                use_compile=compile,
            )
            out = set_path(out, spec.wave_source, wav)
        else:
            for op, p in zip(pre_ops, op_params[: spec.mel_index]):
                for src, tgt in zip(op.sources, op.targets):
                    out = set_path(
                        out, tgt, _run_audio_op_tensor_fast(op, get_path(out, src), p, key=src, use_compile=compile)
                    )

        # LogMelSpectrogram stage (GPU cuFFT / CPU STFT -> mel -> log)
        mel_in = get_path(out, mel_op.sources[0])
        mel = _run_audio_op_tensor_fast(
            mel_op, mel_in, op_params[spec.mel_index], key=mel_op.sources[0], use_compile=compile
        )

        # Post-mel SpecAugment / normalization stage
        single_post_stream = all(
            len(op.sources) == 1 and op.sources[0] == op.targets[0] == spec.mel_target for op in post_ops
        )
        if single_post_stream:
            for op, p in zip(post_ops, op_params[spec.mel_index + 1 :]):
                mel = _run_audio_op_tensor_fast(op, mel, p, key=spec.mel_target, use_compile=compile)
            out = set_path(out, spec.mel_target, mel)
        else:
            out = set_path(out, spec.mel_target, mel)
            for op, p in zip(post_ops, op_params[spec.mel_index + 1 :]):
                for src, tgt in zip(op.sources, op.targets):
                    out = set_path(
                        out, tgt, _run_audio_op_tensor_fast(op, get_path(out, src), p, key=src, use_compile=compile)
                    )

        if record_params:
            out["_params"] = [_extract_params_tree(comp, op_params, i) for i in range(n)]
        return out

    # Raw batched waveform tensor
    if params is None:
        rng = np.random.default_rng() if rng is None else rng
        shapes = spec.ops[0]._batch_shapes(batch)
        params = comp.draw(rng, shapes)
    op_params = [params] if isinstance(params, dict) else list(params)
    return _execute_audio_ops_fused(spec.ops, op_params, batch, use_compile=compile)


def raw_waveform(
    batch: Any,
    pipeline_or_spec: Any,
    params: list[dict[str, Any]] | dict[str, Any] | None = None,
    *,
    rng: np.random.Generator | None = None,
    compile: bool = False,
    record_params: bool = False,
) -> Any:
    """Execute ``audio.raw_waveform`` on a batched dict or batched waveform tensor (CPU or CUDA).

    Fuses contiguous scalar gain/polarity/scale factors and matches reference ``Compose.apply``
    within ``atol=1e-5`` when given identical drawn ``params``.
    """
    spec = pipeline_or_spec if isinstance(pipeline_or_spec, RawWaveformSpec) else match_raw_waveform(pipeline_or_spec)
    if spec is None:
        raise ValueError(f"Pipeline {pipeline_or_spec!r} does not match audio.raw_waveform")

    comp = Compose(*spec.ops)
    if isinstance(batch, Mapping):
        n = _batch_size_of(batch)
        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            params = comp.draw(rng, _shapes_from_batch(comp, batch))
        op_params = [params] if isinstance(params, dict) else list(params)
        out = dict(batch)

        single_stream = all(
            len(op.sources) == 1 and op.sources[0] == op.targets[0] == spec.wave_source for op in spec.ops
        )
        if single_stream:
            wav = _execute_audio_ops_fused(
                spec.ops, op_params, get_path(out, spec.wave_source), key=spec.wave_source, use_compile=compile
            )
            out = set_path(out, spec.wave_source, wav)
        else:
            for op, p in zip(spec.ops, op_params):
                for src, tgt in zip(op.sources, op.targets):
                    out = set_path(
                        out, tgt, _run_audio_op_tensor_fast(op, get_path(out, src), p, key=src, use_compile=compile)
                    )

        if record_params:
            out["_params"] = [_extract_params_tree(comp, op_params, i) for i in range(n)]
        return out

    # Raw batched waveform tensor
    if params is None:
        rng = np.random.default_rng() if rng is None else rng
        shapes = spec.ops[0]._batch_shapes(batch)
        params = comp.draw(rng, shapes)
    op_params = [params] if isinstance(params, dict) else list(params)
    return _execute_audio_ops_fused(spec.ops, op_params, batch, use_compile=compile)


def _run_waveform_to_mel_entry(
    batch: Any, spec: WaveformToMelSpec, params: Any, *, compile: bool = False, record_params: bool = False
):
    return waveform_to_mel(batch, spec, params, compile=compile, record_params=record_params)


def _run_raw_waveform_entry(
    batch: Any, spec: RawWaveformSpec, params: Any, *, compile: bool = False, record_params: bool = False
):
    return raw_waveform(batch, spec, params, compile=compile, record_params=record_params)


AUDIO_FAST_ENTRIES: tuple[FastPathEntry, ...] = (
    FastPathEntry(
        name="audio.waveform_to_mel",
        stage="view",
        modality="audio",
        devices=("cuda", "cpu"),
        matcher=match_waveform_to_mel,
        runner=_run_waveform_to_mel_entry,
        compile_supported=True,
    ),
    FastPathEntry(
        name="audio.raw_waveform",
        stage="view",
        modality="audio",
        devices=("cuda", "cpu"),
        matcher=match_raw_waveform,
        runner=_run_raw_waveform_entry,
        compile_supported=True,
    ),
)


def match_audio_fast_path(pipeline: Any) -> tuple[FastPathEntry, WaveformToMelSpec | RawWaveformSpec] | None:
    """Return ``(entry, spec)`` if ``pipeline`` matches a registered audio fast path, else ``None``."""
    for entry in AUDIO_FAST_ENTRIES:
        spec = entry.matcher(pipeline)
        if spec is not None:
            return entry, spec
    return None


def run_audio_fast_path(
    batch: Any,
    pipeline_or_spec: Any,
    params: Any = None,
    *,
    rng: np.random.Generator | None = None,
    compile: bool = False,
    record_params: bool = False,
) -> Any:
    """Dispatch a matched audio fast path (``audio.waveform_to_mel`` or ``audio.raw_waveform``)."""
    if isinstance(pipeline_or_spec, WaveformToMelSpec):
        return waveform_to_mel(batch, pipeline_or_spec, params, rng=rng, compile=compile, record_params=record_params)
    if isinstance(pipeline_or_spec, RawWaveformSpec):
        return raw_waveform(batch, pipeline_or_spec, params, rng=rng, compile=compile, record_params=record_params)
    matched = match_audio_fast_path(pipeline_or_spec)
    if matched is None:
        raise ValueError(f"Pipeline {pipeline_or_spec!r} does not match any audio fast path")
    entry, spec = matched
    if params is None:
        comp = Compose(*spec.ops)
        rng = np.random.default_rng() if rng is None else rng
        if isinstance(batch, Mapping):
            params = comp.draw(rng, _shapes_from_batch(comp, batch))
        else:
            params = comp.draw(rng, spec.ops[0]._batch_shapes(batch))
    return entry.runner(batch, spec, params, compile=compile, record_params=record_params)


__all__ = [
    "AUDIO_FAST_ENTRIES",
    "RawWaveformSpec",
    "WaveformToMelSpec",
    "match_audio_fast_path",
    "match_raw_waveform",
    "match_waveform_to_mel",
    "raw_waveform",
    "run_audio_fast_path",
    "waveform_to_mel",
]
