import ctypes
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pytest

from stable_datasets.storage import LookupTable, record_index
from stable_datasets.storage.record_index import RecordIndex, atomic_publish_dir


def _columns(n=10):
    return {"fid": np.arange(n) % 3, "pos": np.arange(n) * 100, "h": np.full(n, 7, np.int32)}


def test_write_open_lookup(tmp_path):
    root = str(tmp_path / "idx")
    off = np.array([0, 2, 2, 5, 6, 6, 6, 9, 10, 10, 12])
    values = np.arange(12, dtype=np.uint16) * 3
    RecordIndex.write(root, ["a", "b", "c"], _columns(), ragged=("seg", off, values), store="s")
    idx = RecordIndex(root)
    assert len(idx) == 10 and idx.files == ["a", "b", "c"] and idx.meta["store"] == "s"
    assert idx.pos[4] == 400
    c = idx.lookup([3, 0, 1, 7])
    assert c["fid"].tolist() == [0, 0, 1, 1] and c["n"].tolist() == [1, 2, 0, 1]
    assert c["seg"].tolist() == [15, 0, 3, 27] and c["seg_start"].tolist() == [0, 1, 3, 3]
    c = idx.lookup([3, 7], gather=False)
    assert c["seg"][c["seg_start"]].tolist() == [15, 27]
    assert not any(p.name.startswith("idx.tmp") for p in tmp_path.iterdir())


def test_ragged_values_from_a_file(tmp_path):
    path = tmp_path / "values.bin"
    np.arange(4, dtype=np.uint16).tofile(path)
    root = str(tmp_path / "idx")
    RecordIndex.write(root, [], {"x": np.zeros(2)}, ragged=("seg", [0, 1, 4], str(path)), ragged_dtype="<u2")
    assert RecordIndex(root).lookup([1])["seg"].tolist() == [1, 2, 3]
    assert not path.exists()


def _build_counted(root, counter):
    with open(counter, "a") as f:
        f.write("x")
    RecordIndex.write(root, ["f"], _columns(4))


def _open_shared(base, counter, q):
    idx = RecordIndex.shared("key-1", lambda root: _build_counted(root, counter), 1000, base=base, owner="store")
    q.put(int(idx.pos[3]))


def test_shared_is_built_once_by_concurrent_processes(tmp_path):
    base, counter = str(tmp_path / "base"), str(tmp_path / "count")
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    procs = [ctx.Process(target=_open_shared, args=(base, counter, q)) for _ in range(6)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0] * 6
    assert sorted(q.get(timeout=5) for _ in procs) == [300] * 6
    assert open(counter).read() == "x"
    (idx_dir,) = (d for d in os.listdir(base) if not d.endswith(".lock"))
    meta = json.load(open(f"{base}/{idx_dir}/meta.json"))
    assert meta["owner"] == "store" and "build_s" in meta


def test_a_new_index_of_the_owner_removes_the_old_one(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path))
    a = RecordIndex.shared("v1", lambda r: RecordIndex.write(r, [], _columns(2)), 10, owner="store")
    b = RecordIndex.shared("v2", lambda r: RecordIndex.write(r, [], _columns(3)), 10, owner="store")
    assert not os.path.exists(a.root) and len(b) == 3
    again = RecordIndex.shared("v2", lambda r: pytest.fail("built twice"), 10, owner="store")
    assert again.root == b.root


def test_an_index_of_another_format_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path))
    first = RecordIndex.shared("k", lambda r: RecordIndex.write(r, [], _columns(2)), 10)
    meta = json.load(open(f"{first.root}/meta.json"))
    meta["version"] = record_index.VERSION - 1
    json.dump(meta, open(f"{first.root}/meta.json", "w"))
    with pytest.raises(ValueError, match="format"):
        RecordIndex(first.root)
    rebuilt = RecordIndex.shared("k", lambda r: RecordIndex.write(r, [], _columns(5)), 10)
    assert rebuilt.root == first.root and len(rebuilt) == 5


def test_renameat2_has_explicit_ctypes_signature():
    fn = record_index._get_renameat2()
    if sys.platform == "linux" and fn:
        assert fn.argtypes == [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        assert fn.restype is ctypes.c_int


def test_atomic_publish_dir_overwrite_false_rejects_existing_empty_dir(tmp_path, monkeypatch):
    # 1. Native path (renameat2 RENAME_NOREPLACE on Linux)
    dest = tmp_path / "empty_dest"
    dest.mkdir()
    src = tmp_path / "src_dir"
    src.mkdir()
    (src / "payload.txt").write_text("ok")

    with pytest.raises(FileExistsError):
        atomic_publish_dir(src, dest, overwrite=False)
    assert list(dest.iterdir()) == []
    assert (src / "payload.txt").read_text() == "ok"

    # 2. Fallback path (platforms without renameat2)
    monkeypatch.setattr(record_index, "_get_renameat2", lambda: False)
    with pytest.raises(FileExistsError):
        atomic_publish_dir(src, dest, overwrite=False)
    assert list(dest.iterdir()) == []

    # 3. RecordIndex.write and LookupTable.write both reject an existing empty directory when overwrite=False
    with pytest.raises(FileExistsError):
        RecordIndex.write(dest, [], _columns(2), overwrite=False)
    with pytest.raises(FileExistsError):
        LookupTable.write(dest, [0], [1], np.array([1.0], np.float32), overwrite=False)
    assert list(dest.iterdir()) == []


def test_write_handles_trailing_slash_root(tmp_path):
    root_no_slash = str(tmp_path / "trailing_idx")
    root_with_slash = f"{root_no_slash}/"

    RecordIndex.write(root_with_slash, ["a", "b"], _columns(4))
    idx = RecordIndex(root_with_slash)
    assert idx.root == root_no_slash and len(idx) == 4 and idx.files == ["a", "b"]
    assert not any(".tmp." in p.name for p in tmp_path.iterdir())
    assert not any(".tmp." in p.name for p in (tmp_path / "trailing_idx").iterdir())

    # Overwrite with trailing slash also works cleanly
    RecordIndex.write(root_with_slash, ["c"], _columns(5), overwrite=True)
    idx2 = RecordIndex(root_with_slash)
    assert len(idx2) == 5 and idx2.files == ["c"]
