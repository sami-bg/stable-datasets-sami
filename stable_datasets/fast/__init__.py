"""Fast GPU/Triton decode and fused view kernels (2D/video, audio, and 1D time series)."""

from .audio import (
    AUDIO_FAST_ENTRIES,
    match_audio_fast_path,
    match_raw_waveform,
    match_waveform_to_mel,
    raw_waveform,
    run_audio_fast_path,
    waveform_to_mel,
)
from .text import (
    TEXT_FAST_ENTRIES,
    TokensWindowMaskSpec,
    match_text_fast_path,
    match_tokens_window_mask,
    run_text_fast_path,
    tokens_window_mask,
)
from .timeseries import (
    TIMESERIES_FAST_ENTRIES,
    FastPathEntry,
    match_timeseries_fast_path,
    match_window_norm_aug,
    run_timeseries_fast_path,
    window_norm_aug,
)
from .views import MEAN, STD, Views, draw_views, view_frames, view_patches


__all__ = [
    "AUDIO_FAST_ENTRIES",
    "MEAN",
    "STD",
    "TEXT_FAST_ENTRIES",
    "TIMESERIES_FAST_ENTRIES",
    "FastPathEntry",
    "TokensWindowMaskSpec",
    "Views",
    "draw_views",
    "match_audio_fast_path",
    "match_raw_waveform",
    "match_text_fast_path",
    "match_timeseries_fast_path",
    "match_tokens_window_mask",
    "match_waveform_to_mel",
    "match_window_norm_aug",
    "raw_waveform",
    "run_audio_fast_path",
    "run_text_fast_path",
    "run_timeseries_fast_path",
    "tokens_window_mask",
    "view_frames",
    "view_patches",
    "waveform_to_mel",
    "window_norm_aug",
]
