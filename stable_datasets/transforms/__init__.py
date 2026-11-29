"""Composable, dict-in/dict-out transforms that draw random parameters before disk decode.

Built from 7 small primitives:
- ``Op`` (``draw``, ``regions``, ``apply``), ``Regions`` (multi-box CSR N-D boxes),
- ``Compose`` (aliased as ``Chain``), ``MultiView``, ``RandomApply``, ``RandomChoice``,
- ``PatchMask`` (sparse patch decoding via ``token_footprints``), ``FittedOp`` (``ZScoreScaler``,
  ``PercentileScaler``), plus ``Opaque`` (silences ``FusionBreakWarning``).

Keys compile once at loader setup into integer slots via ``compile_pipeline()`` so the hot loop performs
zero Python dict lookups. Static ``explain()`` reports decode pushdown, fusion sites, and fusion breaks.
"""

from .audio import FreqMask, LogMelSpectrogram, PolarityInvert, RandomGain, TimeMask
from .combinators import Chain, Compose, MultiView, RandomApply, RandomChoice
from .compiler import CompiledPipeline, compile_pipeline
from .explain import BranchExplain, ExplainReport, FusionBreak, FusionBreakWarning, OpExplain, explain
from .ops import (
    MEAN,
    STD,
    CenterCrop,
    ColorJitter,
    FittedOp,
    Flip,
    GaussianBlur,
    Grayscale,
    Normalize,
    Op,
    Opaque,
    PatchMask,
    PercentileScaler,
    RandomCrop,
    RandomResizedCrop,
    Resize,
    Solarize,
    ZScoreScaler,
)
from .regions import Regions, cover_regions, token_footprints
from .text import PackSequences, SpanMask, Tokenize, TokenMask, TokenWindow, TruncatePad1D, causal_doc_mask
from .timeseries import ChannelMask, GaussianNoise, InstanceNorm1D, NanFill, Pad1D, RandomCrop1D, RandomScale


__all__ = [
    "MEAN",
    "STD",
    "BranchExplain",
    "CenterCrop",
    "Chain",
    "ChannelMask",
    "ColorJitter",
    "CompiledPipeline",
    "Compose",
    "ExplainReport",
    "FittedOp",
    "Flip",
    "FreqMask",
    "FusionBreak",
    "FusionBreakWarning",
    "GaussianBlur",
    "GaussianNoise",
    "Grayscale",
    "InstanceNorm1D",
    "LogMelSpectrogram",
    "MultiView",
    "NanFill",
    "Normalize",
    "Op",
    "OpExplain",
    "Opaque",
    "PackSequences",
    "Pad1D",
    "PatchMask",
    "PercentileScaler",
    "PolarityInvert",
    "RandomApply",
    "RandomChoice",
    "RandomCrop",
    "RandomCrop1D",
    "RandomGain",
    "RandomResizedCrop",
    "RandomScale",
    "Regions",
    "Resize",
    "Solarize",
    "SpanMask",
    "TimeMask",
    "TokenMask",
    "TokenWindow",
    "Tokenize",
    "TruncatePad1D",
    "ZScoreScaler",
    "causal_doc_mask",
    "compile_pipeline",
    "cover_regions",
    "explain",
    "token_footprints",
]
