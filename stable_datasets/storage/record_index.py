"""A per-node index of a store's records: where each record's bytes are and what a reader needs to address its
units, built once and memory-mapped by every loader process on the node (one copy in RAM, not one per worker).

    idx = RecordIndex.shared(key, build, nbytes)      # opened if this node has it, else built by the first process
    c = idx.lookup(rows)                              # every column at rows, plus the rows' ragged values

Layout (a directory):
    meta.json             version, rows, files (fid indexes this list), columns, ragged column, caller's fields
    <column>.npy          one value per record (e.g. fid, pos, size, h, w, mcu_h, mcu_w)
    <ragged>.bin          optional: a variable number of values per record, back to back (e.g. MCU segment lengths)
    <ragged>_off.npy      rows + 1 offsets into it

A dataset staged on an object store keeps its index next to its files (``RecordIndex.upload`` / ``open_remote``):
every node downloads it once and maps the local copy like any other.

Where: $SDS_INDEX_DIR if set, else /dev/shm when the index takes at most half of both the
free shared memory and the free memory (/dev/shm is RAM, and containers often mount only 64 MB of it), else local
disk under ~/.cache/stable_datasets/index, where the page cache keeps what loaders read hot.

Every column is a read-only ``MAP_SHARED`` mapping of the index files (``np.load(mmap_mode="r")``), so the pages are
the page cache's (or tmpfs's), shared by every process that maps them: N workers cost one copy of the index in
physical memory (``Pss`` in ``/proc/<pid>/smaps_rollup`` is ``1/N`` of ``Rss``). A RecordIndex pickles as its
directory, and so does a ``Records`` built from it, so spawned workers map the pages too instead of unpickling private
copies.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from loguru import logger as logging


VERSION = 2
REMOTE_INDEX = "_index"
SHM_BASE = "/dev/shm/sds_index"
DISK_BASE = os.path.expanduser("~/.cache/stable_datasets/index")

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_RENAME_EXCHANGE = 2
_RENAMEAT2 = None
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _thread_lock(path: str) -> threading.Lock:
    key = os.path.abspath(path)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = _THREAD_LOCKS[key] = threading.Lock()
        return lock


def _get_renameat2():
    """Return configured ``libc.renameat2`` function pointer on Linux, or ``False`` if unavailable."""
    global _RENAMEAT2
    if sys.platform != "linux":
        return False
    if _RENAMEAT2 is None:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            fn = getattr(libc, "renameat2", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                fn.restype = ctypes.c_int
                _RENAMEAT2 = fn
            else:
                _RENAMEAT2 = False
        except OSError:
            _RENAMEAT2 = False
    return _RENAMEAT2


def _rename_exchange(src: Path, dest: Path) -> bool:
    """Atomically exchange two existing directories on Linux via ``renameat2(RENAME_EXCHANGE)``."""
    fn = _get_renameat2()
    if not fn:
        return False
    rc = fn(_AT_FDCWD, os.fsencode(src), _AT_FDCWD, os.fsencode(dest), _RENAME_EXCHANGE)
    return rc == 0


def atomic_publish_dir(src: Path | str, dest: Path | str, *, overwrite: bool = False) -> None:
    """Atomically publish staged directory ``src`` to ``dest``.

    When ``dest`` does not exist, publishes in a single rename (using ``renameat2(RENAME_NOREPLACE)`` on Linux when
    ``overwrite=False`` so an existing empty directory raises :class:`FileExistsError` rather than being silently
    replaced). When ``dest`` already exists and ``overwrite=True``, atomically swaps ``src`` and ``dest`` via Linux
    ``renameat2(RENAME_EXCHANGE)`` so concurrent readers never observe a missing directory, then deletes the
    swapped-out old directory (falling back to a sibling backup rename on platforms without ``renameat2``).
    """
    src_p = Path(os.path.abspath(os.fspath(src)))
    dest_p = Path(os.path.abspath(os.fspath(dest)))
    if not overwrite:
        fn = _get_renameat2()
        if fn:
            rc = fn(_AT_FDCWD, os.fsencode(src_p), _AT_FDCWD, os.fsencode(dest_p), _RENAME_NOREPLACE)
            if rc == 0:
                return
            err = ctypes.get_errno()
            if err == errno.EEXIST:
                raise FileExistsError(f"destination already exists at {dest_p}; pass overwrite=True to replace")
            if err not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                raise OSError(err, os.strerror(err), os.fspath(src_p), None, os.fspath(dest_p))
        if dest_p.exists() or dest_p.is_symlink():
            raise FileExistsError(f"destination already exists at {dest_p}; pass overwrite=True to replace")
        try:
            os.rename(src_p, dest_p)
        except OSError as e:
            if e.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.EISDIR) or dest_p.exists() or dest_p.is_symlink():
                raise FileExistsError(f"destination already exists at {dest_p}; pass overwrite=True to replace") from e
            raise
        return

    try:
        os.rename(src_p, dest_p)
        return
    except OSError as e:
        if e.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.EISDIR):
            raise

    if _rename_exchange(src_p, dest_p):
        shutil.rmtree(src_p, ignore_errors=True)
        return

    old = dest_p.parent / f".{dest_p.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    os.rename(dest_p, old)
    try:
        os.rename(src_p, dest_p)
    except BaseException:
        if not dest_p.exists() and old.exists():
            os.rename(old, dest_p)
        raise
    shutil.rmtree(old, ignore_errors=True)


def env_base() -> str | None:
    return os.environ.get("SDS_INDEX_DIR")


def index_base(nbytes: int) -> str:
    """Where to build an index of nbytes: the environment's choice, else /dev/shm if it fits comfortably, else disk."""
    if env_base():
        return env_base()
    from .resources import gb, memory_available, shm_free

    shm = shm_free()
    if shm is not None and nbytes <= 0.5 * min(shm, memory_available()):
        return SHM_BASE
    if shm is not None:
        logging.warning(
            f"INDEX {gb(nbytes)} would take over half of the free shared memory ({gb(shm)}) or memory "
            f"({gb(memory_available())}): building it on disk under {DISK_BASE}"
        )
    return DISK_BASE


def shared_dir(
    key: str,
    build: Callable[[str], None],
    *,
    is_current: Callable[[str], bool],
    nbytes: int = 0,
    base: str | os.PathLike | None = None,
    owner: str | None = None,
    kind: str | None = None,
) -> str:
    """Coordinate single-builder creation of a per-node shared directory under ``base`` (or default index base).

    Uses both an in-process lock and cross-process ``fcntl.flock`` on ``<root>.lock`` with a double-check after
    acquiring the lock, so concurrent threads and processes on a cold start run ``build`` exactly once while peers
    wait.
    When ``owner`` is set, older entries of the same ``(owner, kind)`` are removed after publishing.
    """
    raw_key = f"{kind}:{key}" if kind else key
    name = hashlib.sha1(raw_key.encode()).hexdigest()[:16]
    base_str = None if base is None else os.fspath(base)
    for b in [base_str] if base_str else [env_base(), SHM_BASE, DISK_BASE]:
        if b and is_current(f"{b}/{name}"):
            return f"{b}/{name}"
    resolved_base = base_str or index_base(nbytes)
    os.makedirs(resolved_base, exist_ok=True)
    if nbytes > 0 and shutil.disk_usage(resolved_base).free < 1.1 * nbytes:
        raise RuntimeError(
            f"the index needs ~{nbytes / 1e9:.1f} GB; {resolved_base} has "
            f"{shutil.disk_usage(resolved_base).free / 1e9:.1f} GB free (set $SDS_INDEX_DIR elsewhere)"
        )
    root = f"{resolved_base}/{name}"
    if not is_current(root):
        with _thread_lock(root), open(f"{root}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not is_current(root):
                t0 = time.time()
                build(root)
                fields: dict[str, object] = {"build_s": round(time.time() - t0, 1), "owner": owner}
                if kind is not None:
                    fields["kind"] = kind
                _add_fields(root, **fields)
                if owner is not None:
                    remove_stale(owner, root, kind=kind, extra_bases=(resolved_base,))
    return root


def _resolve_index_files(root: str, meta: Mapping[str, object]) -> list[str]:
    files = list(meta["files"])
    files_base = meta.get("files_base")
    if not isinstance(files_base, str) or not files_base:
        return files
    base_dir = os.path.normpath(os.path.join(root, files_base))
    return [f if (os.path.isabs(f) or "://" in f) else os.path.normpath(os.path.join(base_dir, f)) for f in files]


class RecordIndex:
    def __init__(self, root: str | os.PathLike):
        root_str = os.path.abspath(os.fspath(root))
        with open(f"{root_str}/meta.json") as f:
            meta = json.load(f)
        if meta.get("version") != VERSION:
            raise ValueError(f"index {root_str} has format {meta.get('version')}, expected {VERSION}")
        self.root, self.meta = root_str, meta
        self.files = _resolve_index_files(root_str, meta)
        self.columns = {k: np.load(f"{root_str}/{k}.npy", mmap_mode="r") for k in meta["columns"]}
        self.ragged_name = meta.get("ragged")
        if self.ragged_name:
            self.ragged_off = np.load(f"{root_str}/{self.ragged_name}_off.npy", mmap_mode="r")
            dtype = np.dtype(meta["ragged_dtype"])
            self.ragged = (
                np.memmap(f"{root_str}/{self.ragged_name}.bin", dtype, mode="r")
                if self.ragged_off[-1]
                else np.zeros(0, dtype)
            )

    def __getstate__(self):
        return {"root": self.root}  # pickled by path: the receiving process memory-maps the same pages, no copy

    def __setstate__(self, state):
        self.__init__(state["root"])

    def __len__(self) -> int:
        return self.meta["rows"]

    def __getattr__(self, name):
        columns = self.__dict__.get("columns", {})
        if name in columns:
            return columns[name]
        raise AttributeError(name)

    def lookup(self, rows, gather: bool = True) -> dict[str, np.ndarray]:
        """Every column at rows. With a ragged column: ``n`` (values per row) and, gathered, the rows' values back
        to back with ``<ragged>_start`` each row's first; ``gather=False`` gives the whole ragged array without a
        copy and each row's start in it."""
        rows = np.asarray(rows, np.int64)
        out = {k: np.asarray(v[rows]) for k, v in self.columns.items()}
        if self.ragged_name:
            a, b = self.ragged_off[rows], self.ragged_off[rows + 1]
            n = b - a
            out["n"] = n
            if gather:
                idx = np.repeat(a - np.cumsum(n) + n, n) + np.arange(int(n.sum()))
                out[self.ragged_name] = self.ragged[idx]
                out[f"{self.ragged_name}_start"] = np.cumsum(n) - n
            else:
                out[self.ragged_name] = np.asarray(self.ragged)
                out[f"{self.ragged_name}_start"] = a
        return out

    @staticmethod
    def write(
        root: str | os.PathLike,
        files: list[str],
        columns: Mapping[str, np.ndarray],
        *,
        ragged: tuple[str, np.ndarray, np.ndarray] | None = None,
        overwrite: bool = False,
        **fields,
    ) -> None:
        """Write an index to ``root`` (staged in a sibling temp dir, published atomically). ``ragged``: (name, offsets
        of rows + 1, values) or (name, offsets, path of a file of the values to move in)."""
        lengths = {len(v) for v in columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"index columns of different lengths: {sorted(lengths)}")
        rows = lengths.pop() if lengths else 0
        dest = Path(os.path.abspath(os.fspath(root)))
        if not overwrite and (dest.exists() or dest.is_symlink()):
            raise FileExistsError(f"RecordIndex already exists at {dest}; pass overwrite=True to replace")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        tmp.mkdir(parents=True)
        try:
            for k, v in columns.items():
                np.save(tmp / f"{k}.npy", np.asarray(v))
            meta = {"version": VERSION, "rows": int(rows), "files": list(files), "columns": list(columns), **fields}
            if ragged is not None:
                name, off, values = ragged
                off = np.asarray(off, np.int64)
                if len(off) != rows + 1:
                    raise ValueError("ragged offsets need rows + 1 entries")
                np.save(tmp / f"{name}_off.npy", off)
                if isinstance(values, str | os.PathLike):
                    dtype = meta.get("ragged_dtype")
                    if dtype is None:
                        raise ValueError("a ragged column read from a file needs ragged_dtype=")
                    shutil.move(os.fspath(values), tmp / f"{name}.bin")
                else:
                    values = np.ascontiguousarray(values)
                    values.tofile(tmp / f"{name}.bin")
                    dtype = values.dtype.str
                meta.update(ragged=name, ragged_dtype=dtype)
            with open(tmp / "meta.json", "w") as f:
                json.dump(meta, f)
            atomic_publish_dir(tmp, dest, overwrite=overwrite)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def upload(
        self,
        dest: str,
        *,
        data: bool = True,
        names: list[str] | None = None,
        store=None,
        storage_options: Mapping | None = None,
        **options,
    ):
        """Stage this index (and, with ``data=True``, the files it addresses) on an object store at ``dest``: the
        files as ``dest/<name>`` and the index under ``dest/_index/``, its ``meta.json`` last, so a reader that finds
        it finds everything. ``names`` are the objects' names (default: the files' base names); ``data=False``
        uploads the index only (the files are already there under ``names``). Returns
        :class:`~stable_datasets.storage.sources.Staged`; ``options`` are passed to
        :func:`~stable_datasets.storage.sources.stage_files`.

        Read it back with :meth:`open_remote`; the files' ``fid`` column keeps indexing ``files``.
        """
        from .sources.stage import stage_files

        names = [os.path.basename(f) for f in self.files] if names is None else list(names)
        if len(names) != len(self.files) or len(set(names)) != len(names):
            raise ValueError(f"an index of {len(self.files)} files needs that many distinct names, got {names}")
        items: dict[str, object] = dict(zip(names, self.files)) if data else {}
        for k in self.meta["columns"]:
            items[f"{REMOTE_INDEX}/{k}.npy"] = f"{self.root}/{k}.npy"
        if self.ragged_name:
            items[f"{REMOTE_INDEX}/{self.ragged_name}_off.npy"] = f"{self.root}/{self.ragged_name}_off.npy"
            items[f"{REMOTE_INDEX}/{self.ragged_name}.bin"] = f"{self.root}/{self.ragged_name}.bin"
        meta = {k: v for k, v in self.meta.items() if k not in ("owner", "build_s", "files_base")}
        meta.update(files=names, stage_id=uuid.uuid4().hex)
        items[f"{REMOTE_INDEX}/meta.json"] = json.dumps(meta).encode()
        options.setdefault("commit_last", (f"{REMOTE_INDEX}/meta.json",))
        return stage_files(items, dest, store=store, storage_options=storage_options, **options)

    @classmethod
    def open_remote(
        cls, dest: str, *, store=None, storage_options: Mapping | None = None, base: str | None = None
    ) -> RecordIndex:
        """The index :meth:`upload` staged at ``dest``, downloaded once per node (like :meth:`shared`: the first
        process fetches it, the others wait and map it) with ``files`` rewritten to the staged objects' locations
        (``dest/<name>``), ready for ``ObjectSource(index.files, store=...)`` or ``open_source``. Re-staging the
        dataset makes a new index; the old one is removed."""
        from .sources.stage import fetch_files, head_sizes

        with tempfile.TemporaryDirectory() as tmp:
            fetch_files(dest, [f"{REMOTE_INDEX}/meta.json"], tmp, store=store, storage_options=storage_options)
            with open(f"{tmp}/{REMOTE_INDEX}/meta.json") as f:
                meta = json.load(f)
        if meta.get("version") != VERSION:
            raise ValueError(f"the index staged at {dest} has format {meta.get('version')}, expected {VERSION}")
        members = [f"{REMOTE_INDEX}/{k}.npy" for k in meta["columns"]]
        if meta.get("ragged"):
            members += [f"{REMOTE_INDEX}/{meta['ragged']}_off.npy", f"{REMOTE_INDEX}/{meta['ragged']}.bin"]
        nbytes = sum(head_sizes(dest, members, store=store, storage_options=storage_options))
        where = dest.rstrip("/")

        def build(root: str) -> None:
            """Download the remote index to ``root`` and rewrite ``files`` to staged object URIs."""
            dest_p = Path(os.path.abspath(root))
            tmp_root = str(dest_p.parent / f".{dest_p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
            try:
                fetch_files(dest, members, tmp_root, store=store, storage_options=storage_options)
                for member in members:
                    os.replace(f"{tmp_root}/{member}", f"{tmp_root}/{os.path.basename(member)}")
                shutil.rmtree(f"{tmp_root}/{REMOTE_INDEX}")
                local = {k: v for k, v in meta.items() if k != "files_base"}
                local["files"] = [f"{where}/{n}" for n in meta["files"]]
                with open(f"{tmp_root}/meta.json", "w") as f:
                    json.dump(local, f)
                atomic_publish_dir(tmp_root, dest_p, overwrite=True)
            finally:
                shutil.rmtree(tmp_root, ignore_errors=True)

        key = f"remote:{where}:{meta.get('stage_id')}"
        return cls.shared(key, build, nbytes, base=base, owner=f"remote:{where}")

    @classmethod
    def shared(
        cls, key: str, build: Callable[[str], None], nbytes: int, *, base: str | None = None, owner: str | None = None
    ) -> RecordIndex:
        """The node's index named by ``key`` (a string that changes whenever the indexed data does): opened if
        present, else ``build(root)`` by the first process to get here while the others wait. ``owner`` (e.g. the
        store's path) marks the index so a new build removes the owner's older ones."""

        def _build_clean(root: str) -> None:
            shutil.rmtree(root, ignore_errors=True)  # an index of an older format
            build(root)

        root = shared_dir(key, _build_clean, is_current=_current, nbytes=nbytes, base=base, owner=owner)
        return cls(root)


def _current(root: str) -> bool:
    try:
        with open(f"{root}/meta.json") as f:
            meta = json.load(f)
            return meta.get("version") == VERSION and meta.get("kind") is None
    except (OSError, ValueError):
        return False


def _add_fields(root: str, **fields) -> None:
    with open(f"{root}/meta.json") as f:
        meta = json.load(f)
    meta.update(fields)
    tmp = f"{root}/meta.json.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "w") as f:
        json.dump(meta, f)
    os.replace(tmp, f"{root}/meta.json")


def remove_stale(owner: str, keep: str, *, kind: str | None = None, extra_bases: Sequence[str] = ()) -> None:
    """Remove the node's other indexes of ``owner`` (older versions of it), which would otherwise fill /dev/shm."""
    _remove(lambda m: m.get("owner") == owner and m.get("kind") == kind, keep, extra_bases=extra_bases)


def remove_owned(prefix: str, *, kind: str | None = None, extra_bases: Sequence[str] = ()) -> None:
    """Remove every index of the node whose owner starts with ``prefix`` (e.g. a store's directory)."""
    _remove(
        lambda m: isinstance(m.get("owner"), str) and m["owner"].startswith(prefix) and m.get("kind") == kind,
        "",
        extra_bases=extra_bases,
    )


def _remove(owned: Callable[[Mapping[str, object]], bool], keep: str, *, extra_bases: Sequence[str] = ()) -> None:
    import glob

    bases = {env_base(), SHM_BASE, DISK_BASE, *extra_bases} - {None, ""}
    if keep:
        bases.add(os.path.dirname(os.path.abspath(keep)))
    for b in bases:
        for meta_path in glob.glob(f"{b}/*/meta.json"):
            root = os.path.dirname(meta_path)
            try:
                with open(meta_path) as f:
                    same = owned(json.load(f))
            except (OSError, ValueError):
                continue
            if same and os.path.abspath(root) != os.path.abspath(keep):
                shutil.rmtree(root, ignore_errors=True)
                try:
                    os.remove(f"{root}.lock")
                except FileNotFoundError:
                    pass
