"""A Series pack: variable-length time-series stored in one or more shard files and read by byte range.

A pack stores each series's location in a node-shared :class:`~stable_datasets.storage.record_index.RecordIndex` and
reads only the byte ranges a window needs through any :class:`~stable_datasets.storage.sources.ByteSource`
(``LocalSource``, ``ObjectSource``, ``CachedSource``):

    with SeriesPackWriter(root, dtype="float32", compression="zstd", chunk_len=4096) as w:
        w.add_shard(day1_arrays, name="2020-01-02.bin")
        w.add_shard(day2_arrays, name="2020-01-03.bin")

    pack = SeriesPack.open(root)
    window, stats = pack.read(rows, starts, 1024)          # (B, 1024, *trailing)

Two storage modes are supported:

* **Uncompressed** (``compression=None``): flat row-major ``(T, *trailing)`` bytes per series; window reads go straight
  into the output tensor via ``read_into`` when available.
* **Chunk-compressed** (``compression="zstd" | "lz4"``): each series is split along time into ``chunk_len``-step chunks
  stored in channel-first ``(*trailing, chunk_T)`` order (contiguous per-channel runs compress strongly), with ragged
  chunk byte offsets in ``RecordIndex``. Reads fetch and decompress only the chunks that overlap the requested windows
  in one coalesced ``ByteSource.read_ranges`` call.

For a Lance-backed dataset with a ``Series`` column, :func:`series_pack` still builds and opens a single-file
uncompressed pack next to the Lance cache on first use.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from loguru import logger as logging

from .record_index import RecordIndex
from .sources import ByteSource, coalesce, is_remote_uri, open_source


_CHUNK_BYTES = 256 << 20
SERIES_COMPRESSIONS: tuple[str, ...] = ("zstd", "lz4")
CompressionName = Literal["zstd", "lz4"] | None


def _validate_compression(compression: CompressionName, chunk_len: int | None) -> tuple[CompressionName, int | None]:
    if compression is None:
        return None, None
    if compression not in SERIES_COMPRESSIONS:
        raise ValueError(f"compression must be one of {SERIES_COMPRESSIONS} or None, got {compression!r}")
    if chunk_len is None or int(chunk_len) < 1:
        raise ValueError(f"chunk_len must be an integer >= 1 when compression is set, got {chunk_len!r}")
    return compression, int(chunk_len)


def _make_compressor(name: str, level: int | None):
    from ..codecs.chunks import _compressor

    return _compressor(name, level)


def _make_decompressor(name: str):
    from ..codecs.chunks import decompressor

    return decompressor(name)


def _encode_chunk_array(piece: np.ndarray, trailing: tuple[int, ...]) -> bytes:
    """Pack a ``(chunk_T, *trailing)`` slice into contiguous ``(*trailing, chunk_T)`` bytes."""
    if len(trailing) == 0:
        return np.ascontiguousarray(piece).tobytes()
    if len(trailing) == 1:
        return np.ascontiguousarray(piece.T).tobytes()
    return np.ascontiguousarray(np.moveaxis(piece, 0, -1)).tobytes()


def _copy_chunk_slice(
    chunk_arr: np.ndarray,
    out_np: np.ndarray,
    sample: int,
    dst_lo: int,
    dst_hi: int,
    src_lo: int,
    src_hi: int,
    trailing_ndim: int,
    ch: np.ndarray | None,
) -> None:
    """Copy steps ``[src_lo, src_hi)`` (and optional ``ch`` subset) from ``(*trailing, chunk_T)`` into ``out_np``."""
    if trailing_ndim == 0:
        out_np[sample, dst_lo:dst_hi] = chunk_arr[src_lo:src_hi]
    elif trailing_ndim == 1:
        if ch is None:
            out_np[sample, dst_lo:dst_hi] = chunk_arr[:, src_lo:src_hi].T
        else:
            out_np[sample, dst_lo:dst_hi] = chunk_arr[ch, src_lo:src_hi].T
    else:
        sub = chunk_arr[..., src_lo:src_hi] if ch is None else chunk_arr[ch, ..., src_lo:src_hi]
        out_np[sample, dst_lo:dst_hi] = np.moveaxis(sub, -1, 0)


def _resolve_local_files(pack_dir: Path, files: list[str]) -> list[str]:
    """Keep recorded file paths when present, falling back to sibling basenames if the pack directory moved."""
    if not files or any(is_remote_uri(f) for f in files):
        return list(files)
    if all(os.path.exists(f) for f in files):
        return list(files)
    relocated = [str(pack_dir / Path(f).name) for f in files]
    if all(os.path.exists(f) for f in relocated):
        return relocated
    return list(files)


@dataclass(frozen=True)
class ReadStats:
    """What :meth:`SeriesPack.read` fetched: bytes and coalesced reads, and the raw bytes of the rows it read from."""

    bytes_read: int
    reads: int
    row_bytes: int


class SeriesPackWriter:
    """Incremental writer for single- or multi-shard :class:`SeriesPack` directories.

    Each call to :meth:`add_shard` writes one shard file (for example, one shard per day or month) and appends its
    series metadata. Call :meth:`finalize` (or exit the ``with`` block) to atomically write the ``RecordIndex``.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        *,
        dtype: str | np.dtype | None = None,
        trailing: Sequence[int] | None = None,
        compression: CompressionName = None,
        level: int | None = None,
        chunk_len: int = 4096,
        overwrite: bool = False,
    ) -> None:
        self.root = Path(os.path.abspath(os.fspath(root)))
        self._explicit_dtype = None if dtype is None else np.dtype(dtype)
        self._dtype = self._explicit_dtype
        self._trailing: tuple[int, ...] | None = None if trailing is None else tuple(int(d) for d in trailing)
        if self._trailing is not None and any(d < 0 for d in self._trailing):
            raise ValueError(f"trailing dimensions must be non-negative, got {self._trailing}")
        self.compression, self.chunk_len = _validate_compression(compression, chunk_len)
        self.level = level
        self.overwrite = bool(overwrite)
        self._compress = _make_compressor(self.compression, self.level) if self.compression is not None else None

        self._files: list[str] = []
        self._shard_names: set[str] = set()
        self._fids: list[int] = []
        self._pos: list[int] = []
        self._lengths: list[int] = []
        self._chunk_off_counts: list[int] = []
        self._chunk_offsets_parts: list[np.ndarray] = []
        self._finalized = False

        index_dir = self.root / "_index"
        if index_dir.exists() and not self.overwrite:
            raise FileExistsError(f"SeriesPack index already exists at {index_dir}; pass overwrite=True to replace")
        self.root.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> SeriesPackWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()

    def add_shard(self, series: Iterable[np.ndarray], *, name: str | None = None) -> int:
        """Write an iterable of ``(T, *trailing)`` arrays into a new shard file and return its ``fid``."""
        if self._finalized:
            raise RuntimeError("SeriesPackWriter is already finalized")
        fid = len(self._files)
        shard_name = f"shard_{fid:05d}.bin" if name is None else str(name)
        if not shard_name or "/" in shard_name or "\\" in shard_name or shard_name in (".", "..", "_index"):
            raise ValueError(f"invalid shard name {shard_name!r}: must be a plain filename")
        if shard_name in self._shard_names:
            raise ValueError(f"duplicate shard name {shard_name!r}")

        shard_path = self.root / shard_name
        tmp_path = self.root / f".{shard_name}.tmp.{os.getpid()}"
        shard_pos: list[int] = []
        shard_lengths: list[int] = []
        shard_chunk_counts: list[int] = []
        shard_chunk_offsets: list[np.ndarray] = []
        byte_at = 0

        try:
            with open(tmp_path, "wb") as out:
                for raw in series:
                    arr = self._coerce_array(raw)
                    t = int(arr.shape[0])
                    shard_pos.append(byte_at)
                    shard_lengths.append(t)
                    if self.compression is None:
                        data = np.ascontiguousarray(arr).tobytes()
                        if data:
                            out.write(data)
                            byte_at += len(data)
                    else:
                        assert self.chunk_len is not None and self._compress is not None and self._trailing is not None
                        n_chunks = (t + self.chunk_len - 1) // self.chunk_len if t > 0 else 0
                        offsets = np.empty(n_chunks + 1, dtype=np.int64)
                        offsets[0] = 0
                        rel = 0
                        for c in range(n_chunks):
                            t0 = c * self.chunk_len
                            t1 = min(t0 + self.chunk_len, t)
                            blob = self._compress(_encode_chunk_array(arr[t0:t1], self._trailing))
                            out.write(blob)
                            rel += len(blob)
                            offsets[c + 1] = rel
                        byte_at += rel
                        shard_chunk_counts.append(len(offsets))
                        shard_chunk_offsets.append(offsets)
            tmp_path.replace(shard_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        self._shard_names.add(shard_name)
        self._files.append(shard_name)
        self._fids.extend([fid] * len(shard_lengths))
        self._pos.extend(shard_pos)
        self._lengths.extend(shard_lengths)
        if self.compression is not None:
            self._chunk_off_counts.extend(shard_chunk_counts)
            self._chunk_offsets_parts.extend(shard_chunk_offsets)
        return fid

    def _coerce_array(self, raw) -> np.ndarray:
        arr = np.asarray(raw) if self._explicit_dtype is None else np.asarray(raw, dtype=self._explicit_dtype)
        if arr.ndim < 1:
            raise ValueError(f"each series must have at least 1 dimension (T, *trailing), got shape {arr.shape}")
        if self._dtype is None:
            self._dtype = arr.dtype
        elif arr.dtype != self._dtype:
            raise ValueError(f"series dtype {arr.dtype} does not match pack dtype {self._dtype}")
        trailing = tuple(int(d) for d in arr.shape[1:])
        if self._trailing is None:
            self._trailing = trailing
        elif trailing != self._trailing:
            raise ValueError(f"series shape {arr.shape} has trailing {trailing}, expected {self._trailing}")
        return arr

    def finalize(self, extra_columns: Mapping[str, np.ndarray] | None = None) -> SeriesPack:
        """Atomically write ``_index`` and return the opened :class:`SeriesPack`.

        Args:
            extra_columns: optional mapping of column name to 1D per-series array (length equal to total series
                written, non-colliding with built-in columns ``fid``, ``pos``, ``t``, and ``chunk_offsets``) stored
                alongside the built-in columns in ``pack.index.columns``.
        """
        if self._finalized:
            raise RuntimeError("SeriesPackWriter is already finalized")
        if self._dtype is None or self._trailing is None:
            raise ValueError("cannot finalize an empty SeriesPack without specifying dtype and trailing")

        index_dir = self.root / "_index"
        if index_dir.exists() and not self.overwrite:
            raise FileExistsError(f"SeriesPack index already exists at {index_dir}")

        n_series = len(self._lengths)
        columns: dict[str, np.ndarray] = {
            "fid": np.asarray(self._fids, dtype=np.int32),
            "pos": np.asarray(self._pos, dtype=np.int64),
            "t": np.asarray(self._lengths, dtype=np.int64),
        }
        if extra_columns is not None:
            reserved = {"fid", "pos", "t", "chunk_offsets", "chunk_offsets_off", "meta"}
            for name, values in extra_columns.items():
                if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
                    raise ValueError(f"invalid extra column name {name!r}")
                if name in reserved:
                    raise ValueError(f"extra column {name!r} collides with a built-in SeriesPack index column")
                arr = np.asarray(values)
                if arr.ndim != 1:
                    raise ValueError(f"extra column {name!r} must be 1D, got shape {arr.shape}")
                if len(arr) != n_series:
                    raise ValueError(f"extra column {name!r} has length {len(arr)}, expected {n_series}")
                if arr.dtype.hasobject:
                    raise ValueError(f"extra column {name!r} cannot have object dtype (must be mmap-friendly)")
                columns[name] = arr

        ragged = None
        meta_fields: dict[str, object] = {
            "dtype": self._dtype.str,
            "trailing": list(self._trailing),
            "compression": self.compression,
            "chunk_len": self.chunk_len,
            "files_base": "..",
        }
        if self.compression is not None:
            off = np.empty(n_series + 1, dtype=np.int64)
            off[0] = 0
            if self._chunk_off_counts:
                np.cumsum(np.asarray(self._chunk_off_counts, dtype=np.int64), out=off[1:])
            vals = (
                np.concatenate(self._chunk_offsets_parts) if self._chunk_offsets_parts else np.zeros(0, dtype=np.int64)
            )
            ragged = ("chunk_offsets", off, vals)
            meta_fields["chunk_layout"] = "channel_first"

        RecordIndex.write(str(index_dir), self._files, columns, ragged=ragged, overwrite=self.overwrite, **meta_fields)
        self._finalized = True
        return SeriesPack.open(self.root)


class SeriesPack:
    """Random-access reader over single-file or multi-shard time-series packs (raw or chunk-compressed)."""

    def __init__(
        self,
        index: RecordIndex,
        blob: str | os.PathLike | None = None,
        dtype: str | np.dtype | None = None,
        *,
        source: ByteSource | None = None,
        _files: Sequence[str] | None = None,
    ):
        self._index = index
        resolved_dtype = index.meta.get("dtype") if dtype is None else dtype
        if resolved_dtype is None:
            raise ValueError("SeriesPack requires dtype either as an argument or in RecordIndex metadata")
        self.dtype = np.dtype(resolved_dtype)
        self.trailing = tuple(int(d) for d in index.meta["trailing"])
        self.step_bytes = int(np.prod(self.trailing, dtype=np.int64)) * self.dtype.itemsize
        self.compression, self.chunk_len = _validate_compression(
            index.meta.get("compression"), index.meta.get("chunk_len")
        )
        if self.compression is not None and index.ragged_name != "chunk_offsets":
            raise ValueError(
                f"compressed SeriesPack requires ragged column 'chunk_offsets', got {index.ragged_name!r}"
            )

        self.blob = None if blob is None else os.fspath(blob)
        if _files is not None:
            self._files = [os.fspath(f) for f in _files]
        elif self.blob is not None and (not index.files or index.files == [self.blob]):
            self._files = [self.blob]
        else:
            self._files = list(index.files)
        if self.blob is None and len(self._files) == 1:
            self.blob = self._files[0]

        self._explicit_source = source
        self._source: ByteSource | None = source
        self._decompress = None

    @classmethod
    def write(
        cls,
        root: str | os.PathLike,
        series: Iterable[np.ndarray] | Mapping[str, Iterable[np.ndarray]],
        *,
        dtype: str | np.dtype | None = None,
        trailing: Sequence[int] | None = None,
        compression: CompressionName = None,
        level: int | None = None,
        chunk_len: int = 4096,
        shard_name: str | None = None,
        extra_columns: Mapping[str, np.ndarray] | None = None,
        overwrite: bool = False,
    ) -> SeriesPack:
        """Write a pack to ``root``.

        Pass either an iterable of ``(T, *trailing)`` arrays (written as one shard) or a ``{shard_name: iterable}``
        mapping (written as one shard per entry).
        """
        with SeriesPackWriter(
            root,
            dtype=dtype,
            trailing=trailing,
            compression=compression,
            level=level,
            chunk_len=chunk_len,
            overwrite=overwrite,
        ) as writer:
            if isinstance(series, Mapping):
                for name, shard_series in series.items():
                    writer.add_shard(shard_series, name=name)
            else:
                writer.add_shard(series, name=shard_name)
            return writer.finalize(extra_columns=extra_columns)

    @classmethod
    def open(
        cls,
        path_or_index: str | os.PathLike | RecordIndex,
        *,
        source: ByteSource | None = None,
        store=None,
        storage_options: Mapping | None = None,
    ) -> SeriesPack:
        """Open a :class:`SeriesPack` from a local pack directory, a :class:`RecordIndex`, or a remote URI."""
        if isinstance(path_or_index, RecordIndex):
            index = path_or_index
            files = list(index.files)
        else:
            raw = os.fspath(path_or_index)
            if is_remote_uri(raw):
                index = RecordIndex.open_remote(raw, store=store, storage_options=storage_options)
                files = list(index.files)
                if source is None:
                    source = open_source(files, store=store, storage_options=storage_options)
            else:
                p = Path(raw)
                if (p / "_index" / "meta.json").exists():
                    index = RecordIndex(str(p / "_index"))
                    files = _resolve_local_files(p, index.files)
                elif (p / "meta.json").exists():
                    index = RecordIndex(str(p))
                    files = _resolve_local_files(p.parent, index.files)
                else:
                    raise FileNotFoundError(f"no SeriesPack index found at {p}")
        return cls(index, source=source, _files=files)

    def __len__(self) -> int:
        return len(self.index)

    @property
    def num_series(self) -> int:
        """Number of series stored in this pack."""
        return len(self.index)

    @property
    def channels(self) -> int | None:
        """Leading trailing-dimension size ``C`` for ``(T, C, ...)`` series, or ``None`` for 1D ``(T,)`` series."""
        return self.trailing[0] if self.trailing else None

    @property
    def index(self) -> RecordIndex:
        """Underlying node-shared :class:`RecordIndex` (read-only)."""
        return self._index

    @property
    def record_index(self) -> RecordIndex:
        """Underlying node-shared :class:`RecordIndex` (alias for :attr:`index`)."""
        return self._index

    @property
    def files(self) -> list[str]:
        """Shard file paths or URIs addressed by ``fid``."""
        return list(self._source.files) if self._source is not None else list(self._files)

    def __getstate__(self):
        return {
            "index": self.index,
            "blob": self.blob,
            "dtype": self.dtype.str,
            "source": self._explicit_source,
            "files": self._files,
        }

    def __setstate__(self, state):
        self.__init__(
            state["index"],
            state.get("blob"),
            state.get("dtype"),
            source=state.get("source"),
            _files=state.get("files"),
        )

    @property
    def source(self) -> ByteSource:
        if self._source is None:
            self._source = open_source(self._files)
        return self._source

    def _get_decompressor(self):
        if self._decompress is None:
            assert self.compression is not None
            self._decompress = _make_decompressor(self.compression)
        return self._decompress

    def _fids_for(self, row_indices: np.ndarray) -> np.ndarray:
        if "fid" in self.index.columns:
            return np.asarray(self.index.columns["fid"][row_indices], dtype=np.int64)
        return np.zeros(len(row_indices), dtype=np.int64)

    def lengths(self, rows=None) -> np.ndarray:
        """Steps (``T``) of each series in ``rows``, or all series when ``rows`` is ``None``."""
        t_col = self.index.columns["t"]
        if rows is None:
            return np.asarray(t_col, dtype=np.int64)
        return np.asarray(t_col[np.asarray(rows, np.int64)], dtype=np.int64)

    def _normalize_channels(self, channels) -> tuple[np.ndarray | None, tuple[int, ...]]:
        if channels is None:
            return None, self.trailing
        if not self.trailing:
            raise ValueError("channels subsetting requires series with at least one trailing dimension")
        c_total = self.trailing[0]
        ch = np.asarray(channels, dtype=np.int64)
        if ch.ndim != 1:
            raise ValueError(f"channels must be a 1D sequence of channel indices, got shape {ch.shape}")
        if len(ch):
            ch = np.where(ch < 0, c_total + ch, ch)
            if int(ch.min()) < 0 or int(ch.max()) >= c_total:
                raise IndexError(f"channel index out of range for {c_total} channels")
        out_trailing = (len(ch), *self.trailing[1:])
        if len(ch) == c_total and np.array_equal(ch, np.arange(c_total, dtype=np.int64)):
            return None, self.trailing
        return ch, out_trailing

    def _read_ranges(self, fid: np.ndarray, offset: np.ndarray, size: np.ndarray, gap: int | None):
        if gap is None:
            return self.source.read_ranges(fid, offset, size)
        return self.source.read_ranges(fid, offset, size, gap=gap)

    def read(
        self,
        rows,
        starts,
        length: int,
        *,
        channels=None,
        boxes=None,
        pad_value: float | int = 0,
        pin: bool = False,
        share: bool = False,
        out=None,
        gap: int | None = None,
    ):
        """Read ``(B, length, *out_trailing)`` windows and return ``(tensor, ReadStats)``.

        Row ``i`` holds steps ``[starts[i], starts[i] + length)`` of ``rows[i]``; steps past a series's end are filled
        with ``pad_value``. ``starts`` may be either a single integer (shared across the batch) or a length-``B`` array
        of per-item start steps.

        ``channels`` optionally selects a subset of indices along the first trailing dimension. ``boxes`` =
        ``(sample, t0, t1)`` reads only those step ranges of each row (leaving the rest zero). ``pin`` reads into
        page-locked memory, ``share`` allocates in shared memory inside a DataLoader worker, and ``out`` reads in place
        into a pre-allocated contiguous tensor of shape ``(B, length, *out_trailing)`` and the pack's dtype.
        """
        import torch

        length = int(length)
        if length < 0:
            raise ValueError(f"length must be >= 0, got {length}")

        rows = np.asarray(rows, np.int64)
        if rows.ndim != 1:
            raise ValueError(f"rows must be a 1D array of indices, got shape {rows.shape}")
        n = len(rows)
        if n > 0 and (int(rows.min()) < 0 or int(rows.max()) >= len(self)):
            raise IndexError(f"row index out of bounds for SeriesPack of length {len(self)}")

        starts_arr = np.asarray(starts, np.int64)
        if starts_arr.ndim == 0:
            starts_arr = np.full(n, int(starts_arr), dtype=np.int64)
        elif starts_arr.ndim != 1 or len(starts_arr) != n:
            raise ValueError(f"starts must be a scalar or length-{n} sequence, got shape {starts_arr.shape}")
        if n > 0 and int(starts_arr.min()) < 0:
            raise ValueError("starts must be non-negative")

        ch, out_trailing = self._normalize_channels(channels)
        shape = (n, length, *out_trailing)
        torch_dtype = torch.from_numpy(np.empty(0, self.dtype)).dtype
        if out is None:
            out = handoff_empty(shape, torch_dtype, pin=pin, share=share)
        elif tuple(out.shape) != shape or out.dtype != torch_dtype or not out.is_contiguous():
            raise ValueError(
                f"out must be a contiguous {torch_dtype} tensor of shape {shape}, got {tuple(out.shape)} {out.dtype}"
            )

        if n == 0:
            return out, ReadStats(0, 0, 0)

        t = self.lengths(rows)
        sb = self.step_bytes
        row_bytes = int((t * sb).sum())
        if length == 0 or (ch is not None and len(ch) == 0):
            return out, ReadStats(0, 0, row_bytes)

        lo, hi = starts_arr, np.minimum(starts_arr + length, t)
        if boxes is None:
            sample, t0, t1 = np.arange(n, dtype=np.int64), lo, hi
        else:
            sample, t0, t1 = (np.asarray(a, np.int64) for a in boxes)
            t0, t1 = np.maximum(t0, lo[sample]), np.minimum(t1, hi[sample])
        keep = t1 > t0
        sample, t0, t1 = _merge(sample[keep], t0[keep], t1[keep])

        short = hi - lo < length
        if boxes is not None:
            out.zero_()
            if pad_value != 0 and short.any():
                for i in np.flatnonzero(short).tolist():
                    valid = max(0, int(hi[i] - starts_arr[i]))
                    out[i, valid:] = pad_value
        elif short.any():
            out.fill_(pad_value)

        if not len(t0):
            return out, ReadStats(0, 0, row_bytes)

        if self.compression is None:
            return self._read_uncompressed(rows, starts_arr, length, sample, t0, t1, ch, out, row_bytes, gap)
        return self._read_compressed(rows, starts_arr, sample, t0, t1, ch, out, row_bytes, gap)

    def _read_uncompressed(
        self,
        rows: np.ndarray,
        starts: np.ndarray,
        length: int,
        sample: np.ndarray,
        t0: np.ndarray,
        t1: np.ndarray,
        ch: np.ndarray | None,
        out,
        row_bytes: int,
        gap: int | None,
    ):
        import torch

        sb = self.step_bytes
        range_rows = rows[sample]
        fids = self._fids_for(range_rows)
        size = (t1 - t0) * sb
        offset = self.index.columns["pos"][range_rows] + t0 * sb

        if ch is None:
            dst = (sample * length + t0 - starts[sample]) * sb
            out_bytes = out.view(torch.uint8).numpy().reshape(-1)
            read_into = getattr(self.source, "read_into", None)
            if read_into is not None and gap is None:
                read_into(fids, offset, size, out_bytes, dst)
                return out, ReadStats(int(size.sum()), len(size), row_bytes)
            buf, r_starts = self._read_ranges(fids, offset, size, gap)
            for st, nbytes, d in zip(r_starts.tolist(), size.tolist(), dst.tolist()):
                out_bytes[d : d + nbytes] = buf[st : st + nbytes]
            reads = len(coalesce(fids, offset, size, 0 if gap is None else gap).size)
            return out, ReadStats(int(size.sum()), reads, row_bytes)

        buf, r_starts = self._read_ranges(fids, offset, size, gap)
        out_np = out.numpy()
        for s, a, b, st, nbytes in zip(sample.tolist(), t0.tolist(), t1.tolist(), r_starts.tolist(), size.tolist()):
            steps = b - a
            arr = np.frombuffer(buf[st : st + nbytes], dtype=self.dtype).reshape((steps, *self.trailing))
            dst_lo = a - int(starts[s])
            out_np[s, dst_lo : dst_lo + steps] = arr[:, ch]
        reads = len(coalesce(fids, offset, size, 0 if gap is None else gap).size)
        return out, ReadStats(int(size.sum()), reads, row_bytes)

    def _read_compressed(
        self,
        rows: np.ndarray,
        starts: np.ndarray,
        sample: np.ndarray,
        t0: np.ndarray,
        t1: np.ndarray,
        ch: np.ndarray | None,
        out,
        row_bytes: int,
        gap: int | None,
    ):
        assert self.chunk_len is not None
        clen = self.chunk_len

        c0 = t0 // clen
        c1 = (t1 - 1) // clen + 1
        counts = c1 - c0
        total = int(counts.sum())
        range_idx = np.repeat(np.arange(len(t0), dtype=np.int64), counts)
        within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
        cids = np.repeat(c0, counts) + within
        chunk_rows = rows[sample[range_idx]]

        # Deduplicate (row, chunk_id) across the batch so each touched chunk is fetched and decompressed once.
        span_c = int(cids.max()) + 1
        keys = chunk_rows * span_c + cids
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        u_rows = uniq_keys // span_c
        u_cids = uniq_keys % span_c

        u_fids = self._fids_for(u_rows)
        off_idx = self.index.ragged_off[u_rows] + u_cids
        rel_start = np.asarray(self.index.ragged[off_idx], dtype=np.int64)
        u_sizes = np.asarray(self.index.ragged[off_idx + 1], dtype=np.int64) - rel_start
        u_offsets = np.asarray(self.index.columns["pos"][u_rows], dtype=np.int64) + rel_start

        buf, r_starts = self._read_ranges(u_fids, u_offsets, u_sizes, gap)
        reads = len(coalesce(u_fids, u_offsets, u_sizes, 0 if gap is None else gap).size)

        # Group range requests by unique chunk index so each chunk is decompressed once.
        order = np.argsort(inv, kind="mergesort")
        inv_sorted = inv[order]
        ridx_sorted = range_idx[order]
        u_counts = np.bincount(inv_sorted, minlength=len(u_rows))
        u_starts = np.empty(len(u_rows) + 1, dtype=np.int64)
        u_starts[0] = 0
        np.cumsum(u_counts, out=u_starts[1:])

        decompress = self._get_decompressor()
        t_col = self.index.columns["t"]
        out_np = out.numpy()
        trailing = self.trailing
        trailing_ndim = len(trailing)

        for u in range(len(u_rows)):
            u_row = int(u_rows[u])
            u_cid = int(u_cids[u])
            chunk_t0 = u_cid * clen
            chunk_actual_t = min(clen, int(t_col[u_row]) - chunk_t0)
            st = int(r_starts[u])
            nbytes = int(u_sizes[u])
            raw = decompress(memoryview(buf)[st : st + nbytes])
            chunk_arr = np.frombuffer(raw, dtype=self.dtype).reshape((*trailing, chunk_actual_t))

            p0, p1 = int(u_starts[u]), int(u_starts[u + 1])
            for p in range(p0, p1):
                ri = int(ridx_sorted[p])
                s = int(sample[ri])
                lo = max(int(t0[ri]), chunk_t0)
                hi = min(int(t1[ri]), chunk_t0 + chunk_actual_t)
                dst_lo = lo - int(starts[s])
                _copy_chunk_slice(
                    chunk_arr,
                    out_np,
                    s,
                    dst_lo,
                    dst_lo + (hi - lo),
                    lo - chunk_t0,
                    hi - chunk_t0,
                    trailing_ndim,
                    ch,
                )

        return out, ReadStats(int(u_sizes.sum()), reads, row_bytes)


def handoff_empty(shape, dtype, *, pin: bool = False, share: bool = True):
    """An uninitialised tensor for a batch that is about to leave this process.

    In a DataLoader worker it is allocated in shared memory, so the worker fills it in place and the hand-off to the
    main process copies nothing (a plain tensor is copied into shared memory when it is put on the result queue)."""
    import torch

    out = torch.empty(shape, dtype=dtype, pin_memory=pin)
    if share and not pin and torch.utils.data.get_worker_info() is not None:
        out.share_memory_()
    return out


def _merge(sample, t0, t1):
    """Step ranges of each row, sorted, with those that overlap or touch joined."""
    if len(t0) < 2:
        return sample, t0, t1
    order = np.lexsort((t0, sample))
    sample, t0, t1 = sample[order], t0[order], t1[order]
    span = int(t1.max()) + 1
    end = np.maximum.accumulate(sample * span + t1) - sample * span
    new = np.r_[True, (sample[1:] != sample[:-1]) | (t0[1:] > end[:-1])]
    first = np.flatnonzero(new)
    return sample[first], t0[first], np.maximum.reduceat(t1, first)


__all__ = ["ReadStats", "SERIES_COMPRESSIONS", "SeriesPack", "SeriesPackWriter", "series_pack"]


def series_pack(dataset, column: str) -> SeriesPack:
    """The pack of ``column`` for every physical row of the Lance store ``dataset`` reads (built on first use)."""
    cache = dataset._cache_dir
    lance = getattr(dataset._backend, "_dataset", None)
    if cache is None or lance is None:
        raise ValueError("a Series pack needs a dataset read from a Lance store on local disk")
    dtype = np.dtype(dataset.features[column].dtype)
    files = ",".join(d.path for f in lance.get_fragments() for d in f.data_files())
    stamp = hashlib.sha1(f"{lance.version}:{files}".encode()).hexdigest()[:12]
    blob = Path(cache) / f"_series.{column}.{stamp}.bin"
    index = RecordIndex.shared(
        f"series:{os.path.abspath(blob)}",
        lambda root: _build(dataset, column, dtype, blob, root),
        nbytes=dataset._backend.num_rows * 16,
        owner=os.path.abspath(blob),
    )
    return SeriesPack(index, str(blob), dtype.str)


def _build(dataset, column: str, dtype: np.dtype, blob: Path, root: str) -> None:
    from filelock import FileLock

    backend = dataset._backend
    n_rows = backend.num_rows
    logging.info(f"SERIES PACK of {column!r}: writing {n_rows} rows to {blob} (once; later loaders map it)")
    tmp = blob.with_name(blob.name + ".tmp")
    lengths = np.zeros(n_rows, np.int64)
    sizes = np.zeros(n_rows, np.int64)
    trailing: tuple[int, ...] | None = None
    with FileLock(f"{blob}.lock"):
        write = not blob.exists()
        out = open(tmp, "wb") if write else None
        try:
            at, step = 0, 64
            while at < n_rows:
                rows = np.arange(at, min(at + step, n_rows))
                values = backend.take(rows, [column])[column]
                chunk = 0
                for r, v in zip(rows.tolist(), values):
                    if v is None:
                        raise ValueError(f"column {column!r} has a null at row {r}: a Series pack needs every row")
                    shape = tuple(int(d) for d in v["shape"])
                    if not shape or (trailing is not None and shape[1:] != trailing):
                        raise ValueError(
                            f"column {column!r}: row {r} has shape {shape}, but a Series pack needs one trailing "
                            f"shape for every row (the first rows have {trailing})"
                        )
                    trailing = shape[1:]
                    if len(v["values"]) != int(np.prod(shape, dtype=np.int64)) * dtype.itemsize:
                        raise ValueError(
                            f"column {column!r}: row {r} holds {len(v['values'])} bytes for shape {shape}"
                        )
                    lengths[r], sizes[r] = shape[0], len(v["values"])
                    chunk += len(v["values"])
                if out is not None:
                    out.write(b"".join(v["values"] for v in values))
                at += len(rows)
                step = int(np.clip(_CHUNK_BYTES // max(chunk // len(rows), 1), 1, 4096))
            if out is not None:
                out.close()
                tmp.replace(blob)
                for stale in blob.parent.glob(f"_series.{column}.*.bin"):
                    if stale != blob:
                        stale.unlink(missing_ok=True)
        finally:
            if out is not None:
                out.close()
            tmp.unlink(missing_ok=True)
    pos = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64) if n_rows else np.zeros(0, np.int64)
    RecordIndex.write(
        root,
        [str(blob)],
        {"pos": pos, "t": lengths},
        dtype=dtype.str,
        trailing=list(trailing or ()),
    )
