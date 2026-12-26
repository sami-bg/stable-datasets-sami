"""Read-only ``MAP_SHARED`` lookup table for sorted per-group ``(group_id, key) -> values`` queries.

Backed by :class:`~stable_datasets.storage.record_index.RecordIndex` memory-mapped arrays so multi-worker DataLoaders
share one physical copy of the table across processes with zero per-worker Python dict duplication:

    LookupTable.write(root, group_ids, keys, values, vocab=tickers)
    table = LookupTable.open(root)
    exact = table.lookup(q_groups, q_keys, fill_value=np.nan)
    asof = table.lookup_asof(q_groups, q_keys, fill_value=np.nan)

Or build once per node across concurrent threads/processes:

    table = LookupTable.shared(
        key,
        lambda dest: LookupTable.write(dest, group_ids, keys, values, vocab=tickers),
        owner="my_table",
    )

An optional :class:`Vocab` helper maps string identifiers to compact ``int64`` IDs.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .record_index import RecordIndex, atomic_publish_dir, shared_dir


LOOKUP_VERSION = 1
VOCAB_VERSION = 1
_LOOKUP_KIND = "lookup_table"
DuplicatePolicy = Literal["error", "first", "last"]
_GROUPED_SEARCH_MAX_GROUPS = 2048


def _is_current_table(root: str) -> bool:
    try:
        with open(f"{root}/meta.json") as f:
            meta = json.load(f)
        if meta.get("version") != LOOKUP_VERSION:
            return False
        if not (os.path.exists(f"{root}/entries/meta.json") and os.path.exists(f"{root}/groups/meta.json")):
            return False
        if meta.get("has_vocab") and not os.path.exists(f"{root}/vocab.json"):
            return False
        return True
    except (OSError, ValueError):
        return False


class LookupTable:
    """Memory-mapped read-only ``(group_id: int64, key: int64) -> values`` table with exact and as-of lookups."""

    def __init__(self, root: str | os.PathLike):
        self.root = os.path.abspath(os.fspath(root))
        with open(f"{self.root}/meta.json") as f:
            meta = json.load(f)
        if meta.get("version") != LOOKUP_VERSION:
            raise ValueError(f"LookupTable at {self.root} has format {meta.get('version')}, expected {LOOKUP_VERSION}")
        self.meta = meta
        self._entries = RecordIndex(f"{self.root}/entries")
        self._groups_index = RecordIndex(f"{self.root}/groups")
        self._keys = self._entries.columns["key"]
        self._values = self._entries.columns["value"]
        self._groups = self._groups_index.columns["group_id"]
        self._starts = self._groups_index.columns["start"]
        self._stops = self._groups_index.columns["stop"]
        self.dtype = np.dtype(meta["dtype"])
        self.value_shape = tuple(int(d) for d in meta["value_shape"])
        vocab_path = Path(self.root) / "vocab.json"
        self._vocab: Vocab | None = Vocab.open(vocab_path) if vocab_path.exists() else None

    @classmethod
    def open(cls, path: str | os.PathLike) -> LookupTable:
        """Open a :class:`LookupTable` directory as read-only ``MAP_SHARED`` mappings."""
        return cls(path)

    @classmethod
    def write(
        cls,
        root: str | os.PathLike,
        group_ids,
        keys,
        values,
        *,
        dtype: str | np.dtype | None = None,
        duplicate: DuplicatePolicy = "error",
        vocab: Vocab | Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> LookupTable:
        """Sort ``(group_ids, keys, values)`` by ``(group_id, key)``, stage into a sibling temp dir, publish
        atomically to ``root``, and return the opened :class:`LookupTable`.

        Args:
            root: destination directory.
            group_ids: 1D ``int64`` group identifiers of length ``M``.
            keys: 1D ``int64`` sort/lookup keys of length ``M``.
            values: 1D ``(M,)`` or 2D ``(M, D)`` numeric array of values.
            dtype: optional numeric dtype to cast ``values`` to (defaults to ``values.dtype``).
            duplicate: how to handle duplicate ``(group_id, key)`` pairs: ``"error"`` (default), ``"first"``, or
                ``"last"``.
            vocab: optional :class:`Vocab` or sequence of unique token strings written to ``vocab.json`` inside the
                table directory and loaded automatically onto :attr:`vocab`.
            overwrite: atomically replace an existing table at ``root`` if ``True``, else raise
                :class:`FileExistsError`.
        """
        if duplicate not in ("error", "first", "last"):
            raise ValueError(f"duplicate must be 'error', 'first', or 'last', got {duplicate!r}")

        vocab_obj: Vocab | None = None
        if vocab is not None:
            if isinstance(vocab, Vocab):
                vocab_obj = vocab
            elif isinstance(vocab, str | bytes):
                raise TypeError("vocab must be a Vocab or sequence of token strings, not str/bytes")
            else:
                vocab_obj = Vocab(vocab)

        g = np.asarray(group_ids, dtype=np.int64)
        k = np.asarray(keys, dtype=np.int64)
        v = np.asarray(values) if dtype is None else np.asarray(values, dtype=np.dtype(dtype))
        if g.ndim != 1 or k.ndim != 1:
            raise ValueError(f"group_ids and keys must be 1D, got shapes {g.shape} and {k.shape}")
        if v.ndim not in (1, 2):
            raise ValueError(f"values must be 1D (M,) or 2D (M, D), got shape {v.shape}")
        if not (len(g) == len(k) == len(v)):
            raise ValueError(f"mismatched lengths: group_ids={len(g)}, keys={len(k)}, values={len(v)}")
        if v.dtype.kind not in "biuf":
            raise ValueError(f"values must have a numeric or boolean dtype, got {v.dtype}")

        if len(g) > 1:
            order = np.lexsort((k, g))
            g, k, v = g[order], k[order], v[order]
            same = (g[1:] == g[:-1]) & (k[1:] == k[:-1])
            if same.any():
                if duplicate == "error":
                    pos = int(np.flatnonzero(same)[0])
                    raise ValueError(
                        f"duplicate (group_id, key) pair ({int(g[pos])}, {int(k[pos])}); "
                        "pass duplicate='first' or duplicate='last' to resolve"
                    )
                if duplicate == "first":
                    keep = np.r_[True, ~same]
                else:
                    keep = np.r_[~same, True]
                g, k, v = g[keep], k[keep], v[keep]

        if len(g):
            uniq_g, starts, counts = np.unique(g, return_index=True, return_counts=True)
            starts = starts.astype(np.int64)
            stops = (starts + counts).astype(np.int64)
        else:
            uniq_g = np.zeros(0, dtype=np.int64)
            starts = np.zeros(0, dtype=np.int64)
            stops = np.zeros(0, dtype=np.int64)

        dest = Path(os.path.abspath(os.fspath(root)))
        if (dest.exists() or dest.is_symlink()) and not overwrite:
            raise FileExistsError(f"LookupTable already exists at {dest}; pass overwrite=True to replace")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        tmp.mkdir(parents=True)
        try:
            RecordIndex.write(str(tmp / "entries"), [], {"key": k, "value": np.ascontiguousarray(v)})
            RecordIndex.write(
                str(tmp / "groups"),
                [],
                {"group_id": uniq_g, "start": starts, "stop": stops},
            )
            if vocab_obj is not None:
                Vocab.write(tmp / "vocab.json", vocab_obj.tokens)
            meta = {
                "version": LOOKUP_VERSION,
                "kind": _LOOKUP_KIND,
                "num_entries": int(len(g)),
                "num_groups": int(len(uniq_g)),
                "dtype": v.dtype.str,
                "value_shape": [int(d) for d in v.shape[1:]],
                "has_vocab": vocab_obj is not None,
            }
            with open(tmp / "meta.json", "w") as f:
                json.dump(meta, f)
            atomic_publish_dir(tmp, dest, overwrite=overwrite)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return cls(dest)

    @classmethod
    def shared(
        cls,
        key: str,
        build: Callable[[Path], Any],
        *,
        base: str | os.PathLike | None = None,
        owner: str | None = None,
        nbytes: int = 0,
    ) -> LookupTable:
        """Open a node-shared :class:`LookupTable` named by ``key``, building it once under an exclusive lock if absent.

        ``build(dest: Path)`` must write the table to ``dest`` (typically via ``LookupTable.write(dest, ...)``); any
        return value from ``build`` is ignored. Concurrent threads and processes on the same node wait on the lock and
        map the finished table without rebuilding. When ``owner`` is set (e.g. a logical table name), older versions
        with the same ``owner`` are removed after publishing (passing ``owner=None``, the default, leaves other tables
        untouched).
        """

        def _stage_and_publish(root_str: str) -> None:
            dest = Path(root_str)
            tmp = dest.parent / f".{dest.name}.stage.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            try:
                build(tmp)
                if not _is_current_table(str(tmp)):
                    raise RuntimeError(f"LookupTable.shared build callback did not write a valid table to {tmp}")
                atomic_publish_dir(tmp, dest, overwrite=True)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

        root = shared_dir(
            key,
            _stage_and_publish,
            is_current=_is_current_table,
            nbytes=nbytes,
            base=base,
            owner=owner,
            kind=_LOOKUP_KIND,
        )
        return cls(root)

    def __getstate__(self):
        return {"root": self.root}

    def __setstate__(self, state):
        self.__init__(state["root"])

    def __len__(self) -> int:
        return int(self.meta["num_entries"])

    @property
    def num_entries(self) -> int:
        """Total number of ``(group_id, key)`` rows stored."""
        return int(self.meta["num_entries"])

    @property
    def num_groups(self) -> int:
        """Number of distinct groups stored."""
        return int(self.meta["num_groups"])

    @property
    def value_dim(self) -> int | None:
        """Trailing width ``D`` for 2D ``(M, D)`` values, or ``None`` for 1D ``(M,)`` values."""
        return self.value_shape[0] if self.value_shape else None

    @property
    def groups(self) -> np.ndarray:
        """Sorted unique ``int64`` group IDs (read-only memory map)."""
        return self._groups

    @property
    def vocab(self) -> Vocab | None:
        """Optional owned :class:`Vocab` loaded from ``vocab.json``, or ``None``."""
        return self._vocab

    @property
    def entries_index(self) -> RecordIndex:
        """Underlying :class:`RecordIndex` holding ``key`` and ``value`` columns."""
        return self._entries

    @property
    def groups_index(self) -> RecordIndex:
        """Underlying :class:`RecordIndex` holding ``group_id``, ``start``, and ``stop`` columns."""
        return self._groups_index

    def _validate_fill_value(self, fill_value) -> None:
        if self.dtype.kind != "f":
            try:
                is_nan = bool(math.isnan(fill_value))
            except TypeError:
                is_nan = False
            if is_nan:
                raise ValueError(
                    f"fill_value cannot be NaN for {self.dtype} LookupTable; pass a {self.dtype}-compatible fill_value"
                )

    def _find_group_span(self, gid: int) -> tuple[int, int] | None:
        n_groups = len(self._groups)
        if n_groups == 0:
            return None
        gi = int(np.searchsorted(self._groups, gid))
        if gi >= n_groups or int(self._groups[gi]) != gid:
            return None
        return int(self._starts[gi]), int(self._stops[gi])

    def _search_group_asof(self, lo: int, hi: int, qk_1d: np.ndarray) -> np.ndarray:
        rel = np.searchsorted(self._keys[lo:hi], qk_1d, side="right") - 1
        return np.where(rel >= 0, lo + rel, -1)

    def _find_asof_1d(self, q_groups: np.ndarray, q_keys: np.ndarray) -> np.ndarray:
        """For each query ``i``, index of the last entry in ``q_groups[i]`` with ``key <= q_keys[i]``, or ``-1``."""
        n = len(q_groups)
        pos = np.full(n, -1, dtype=np.int64)
        if n == 0 or self.num_entries == 0:
            return pos

        n_groups = len(self._groups)
        g_pos = np.searchsorted(self._groups, q_groups)
        g_safe = np.minimum(g_pos, n_groups - 1)
        valid_g = (g_pos < n_groups) & (self._groups[g_safe] == q_groups)
        vidx = np.flatnonzero(valid_g)
        if len(vidx) == 0:
            return pos

        vg = g_pos[vidx]
        if int(vg.min()) == int(vg.max()):
            gi = int(vg[0])
            pos[vidx] = self._search_group_asof(int(self._starts[gi]), int(self._stops[gi]), q_keys[vidx])
            return pos

        order = np.argsort(vg, kind="mergesort")
        vg_s = vg[order]
        vidx_s = vidx[order]
        splits = np.flatnonzero(vg_s[1:] != vg_s[:-1]) + 1
        n_touched = len(splits) + 1

        if n_touched <= _GROUPED_SEARCH_MAX_GROUPS or len(vidx) >= 4 * n_touched:
            qk_s = q_keys[vidx_s]
            run_starts = np.r_[0, splits]
            run_ends = np.r_[splits, len(vg_s)]
            for s, e in zip(run_starts.tolist(), run_ends.tolist()):
                gi = int(vg_s[s])
                pos[vidx_s[s:e]] = self._search_group_asof(int(self._starts[gi]), int(self._stops[gi]), qk_s[s:e])
            return pos

        # Many distinct groups with few queries each: vectorized binary search avoids a Python loop over groups.
        lo = np.asarray(self._starts[vg], dtype=np.int64)
        hi = np.asarray(self._stops[vg], dtype=np.int64)
        qk_v = q_keys[vidx]
        a, b = lo.copy(), hi.copy()
        steps = int((hi - lo).max()).bit_length()
        for _ in range(steps):
            mid = (a + b) >> 1
            active = a < b
            safe_mid = np.where(active, mid, 0)
            le = self._keys[safe_mid] <= qk_v
            a = np.where(active & le, mid + 1, a)
            b = np.where(active & ~le, mid, b)
        pos[vidx] = np.where(a > lo, a - 1, -1)
        return pos

    def _gather(self, pos: np.ndarray, hit: np.ndarray, lead_shape: tuple[int, ...], fill_value) -> np.ndarray:
        self._validate_fill_value(fill_value)
        out = np.full((len(pos), *self.value_shape), fill_value, dtype=self.dtype)
        if hit.any():
            out[hit] = self._values[pos[hit]]
        return out.reshape((*lead_shape, *self.value_shape))

    def lookup(self, group_ids, keys, *, fill_value=np.nan) -> np.ndarray:
        """Vectorized exact ``(group_id, key)`` lookup.

        ``group_ids`` and ``keys`` are broadcast together; returns an array of shape ``(*broadcast_shape, *value_shape)``
        filled with ``fill_value`` wherever a group or key is absent.
        """
        if np.ndim(group_ids) == 0:
            qk = np.asarray(keys, dtype=np.int64)
            lead_shape = qk.shape
            span = self._find_group_span(int(np.asarray(group_ids, dtype=np.int64).item()))
            if span is None or qk.size == 0:
                self._validate_fill_value(fill_value)
                return np.full((*lead_shape, *self.value_shape), fill_value, dtype=self.dtype)
            qk_1d = qk.reshape(-1)
            pos = self._search_group_asof(span[0], span[1], qk_1d)
            hit = pos >= 0
            if hit.any():
                hit[hit] &= self._keys[pos[hit]] == qk_1d[hit]
            return self._gather(pos, hit, lead_shape, fill_value)

        qg, qk = np.broadcast_arrays(np.asarray(group_ids, dtype=np.int64), np.asarray(keys, dtype=np.int64))
        lead_shape = qg.shape
        qg_1d, qk_1d = qg.reshape(-1), qk.reshape(-1)
        pos = self._find_asof_1d(qg_1d, qk_1d)
        hit = pos >= 0
        if hit.any():
            hit[hit] &= self._keys[pos[hit]] == qk_1d[hit]
        return self._gather(pos, hit, lead_shape, fill_value)

    def lookup_asof(self, group_ids, keys, *, fill_value=np.nan) -> np.ndarray:
        """Vectorized as-of lookup (last entry in ``group_id`` with ``stored_key <= key``).

        ``group_ids`` and ``keys`` are broadcast together; returns an array of shape ``(*broadcast_shape, *value_shape)``
        filled with ``fill_value`` when the group is missing or all of its entries have ``stored_key > key``.
        """
        if np.ndim(group_ids) == 0:
            qk = np.asarray(keys, dtype=np.int64)
            lead_shape = qk.shape
            span = self._find_group_span(int(np.asarray(group_ids, dtype=np.int64).item()))
            if span is None or qk.size == 0:
                self._validate_fill_value(fill_value)
                return np.full((*lead_shape, *self.value_shape), fill_value, dtype=self.dtype)
            pos = self._search_group_asof(span[0], span[1], qk.reshape(-1))
            return self._gather(pos, pos >= 0, lead_shape, fill_value)

        qg, qk = np.broadcast_arrays(np.asarray(group_ids, dtype=np.int64), np.asarray(keys, dtype=np.int64))
        lead_shape = qg.shape
        pos = self._find_asof_1d(qg.reshape(-1), qk.reshape(-1))
        return self._gather(pos, pos >= 0, lead_shape, fill_value)


class Vocab:
    """Minimal immutable string <-> ``int64`` vocabulary sidecar."""

    def __init__(self, tokens: Sequence[str]):
        toks = tuple(tokens)
        if any(not isinstance(t, str) for t in toks):
            raise TypeError("Vocab tokens must all be strings")
        to_id = {t: i for i, t in enumerate(toks)}
        if len(to_id) != len(toks):
            raise ValueError("Vocab tokens must be unique")
        self.tokens: tuple[str, ...] = toks
        self._to_id: dict[str, int] = to_id
        if toks:
            arr = np.array(toks, dtype=str)
            order = np.argsort(arr)
            self._sorted_tokens = arr[order]
            self._sorted_ids = order.astype(np.int64)
        else:
            self._sorted_tokens = np.empty(0, dtype=str)
            self._sorted_ids = np.empty(0, dtype=np.int64)

    @classmethod
    def write(cls, path: str | os.PathLike, tokens: Sequence[str], *, overwrite: bool = False) -> Vocab:
        """Write a vocabulary sidecar JSON file atomically to ``path`` and return the :class:`Vocab`."""
        vocab = cls(tokens)
        dest = Path(path)
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Vocab already exists at {dest}; pass overwrite=True to replace")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"version": VOCAB_VERSION, "tokens": list(vocab.tokens)}, f)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        return vocab

    @classmethod
    def open(cls, path: str | os.PathLike) -> Vocab:
        """Open a vocabulary sidecar written by :meth:`write`."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != VOCAB_VERSION:
            raise ValueError(f"Vocab at {path} has format {data.get('version')}, expected {VOCAB_VERSION}")
        return cls(data["tokens"])

    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(self, token: object) -> bool:
        return token in self._to_id

    def __getitem__(self, token: str) -> int:
        return self._to_id[token]

    def encode(self, items: str | Sequence[str] | np.ndarray, *, missing: int = -1) -> int | np.ndarray:
        """Map one string (returns ``int``) or an array/sequence of strings (returns ``int64`` ndarray) to IDs."""
        if isinstance(items, str):
            return self._to_id.get(items, int(missing))
        arr = np.asarray(items, dtype=str)
        out = np.full(arr.shape, int(missing), dtype=np.int64)
        if arr.size == 0 or len(self._sorted_tokens) == 0:
            return out
        flat = arr.reshape(-1)
        pos = np.searchsorted(self._sorted_tokens, flat)
        safe = np.minimum(pos, len(self._sorted_tokens) - 1)
        hit = (pos < len(self._sorted_tokens)) & (self._sorted_tokens[safe] == flat)
        out_flat = out.reshape(-1)
        out_flat[hit] = self._sorted_ids[safe[hit]]
        return out

    def decode(self, ids: int | Sequence[int] | np.ndarray, *, missing: str = "") -> str | list[str]:
        """Map one ID (returns ``str``) or a 1D sequence/array of IDs (returns ``list[str]``) back to strings."""
        n = len(self.tokens)
        if isinstance(ids, int | np.integer):
            i = int(ids)
            return self.tokens[i] if 0 <= i < n else missing
        return [self.tokens[i] if 0 <= i < n else missing for i in np.asarray(ids, dtype=np.int64).tolist()]


__all__ = ["LOOKUP_VERSION", "VOCAB_VERSION", "LookupTable", "Vocab"]
