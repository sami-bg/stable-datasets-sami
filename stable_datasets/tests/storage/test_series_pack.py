"""``SeriesPack``: single-file and multi-shard time-series packs with optional chunked compression."""

from __future__ import annotations

import json
import pickle
import shutil

import numpy as np
import pytest
import torch

from stable_datasets.core.cache import open_cache
from stable_datasets.core.dataset import StableDataset
from stable_datasets.core.schema import DatasetInfo, Features, Series, Value
from stable_datasets.storage import ReadStats, SeriesPack, SeriesPackWriter
from stable_datasets.storage.record_index import RecordIndex, atomic_publish_dir
from stable_datasets.storage.rows import RowStorage, write_lance_cache
from stable_datasets.storage.series_pack import _merge, series_pack
from stable_datasets.storage.sources import CachedSource, LocalSource, ObjectSource


def _make_lance_dataset(tmp_path, features: Features, rows: list[dict]) -> StableDataset:
    cache_dir = tmp_path / "cache"
    meta = write_lance_cache(enumerate(rows), features, cache_dir, num_encode_workers=0)
    opened = open_cache(meta.cache_dir, features)
    return StableDataset(
        features=features,
        info=DatasetInfo(features=features),
        backend=opened.backend,
        num_rows=opened.num_rows,
        storage=RowStorage(),
    )


@pytest.fixture(autouse=True)
def _index_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SDS_INDEX_DIR", str(tmp_path / "index"))


def _dataset(tmp_path, arrays, dtype="float32"):
    features = Features({"x": Series(dtype=dtype), "label": Value("int64")})
    rows = [{"x": a, "label": i} for i, a in enumerate(arrays)]
    return _make_lance_dataset(tmp_path, features, rows)


def _arrays(n=6, c=3, dtype=np.float32, lengths=None):
    rng = np.random.default_rng(0)
    lengths = lengths if lengths is not None else [200 + 17 * i for i in range(n)]
    return [rng.standard_normal((t, c)).astype(dtype) for t in lengths]


class _SpyByteSource:
    """Minimal ByteSource (read_ranges only, no read_into) that records every call."""

    def __init__(self, inner: LocalSource):
        self._inner = inner
        self.files = list(inner.files)
        self.calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def read_ranges(self, fid, offset, size, *, gap: int = 0):
        f = np.asarray(fid, dtype=np.int64)
        o = np.asarray(offset, dtype=np.int64)
        s = np.asarray(size, dtype=np.int64)
        self.calls.append((f.copy(), o.copy(), s.copy()))
        return self._inner.read_ranges(f, o, s, gap=gap)


# ---- Existing Lance-backed single-file SeriesPack tests -------------------------------------------------------


def test_windows_equal_the_rows_steps(tmp_path):
    arrays = _arrays()
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    rows = np.array([4, 0, 2, 5])
    starts = np.array([10, 0, 100, 90])
    window, stats = pack.read(rows, starts, 64)
    assert window.shape == (4, 64, 3) and window.dtype == torch.float32
    for i, (r, s) in enumerate(zip(rows, starts)):
        np.testing.assert_array_equal(window[i].numpy(), arrays[r][s : s + 64])
    assert stats.bytes_read == 4 * 64 * 3 * 4
    assert stats.row_bytes == sum(arrays[r].nbytes for r in rows)
    assert stats.reads == 4


def test_a_window_past_a_short_rows_end_is_padded(tmp_path):
    arrays = _arrays(lengths=[30, 80, 50])
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    window, _ = pack.read(np.array([0, 1, 2]), np.array([0, 20, 10]), 64, pad_value=-7.0)
    np.testing.assert_array_equal(window[0, :30].numpy(), arrays[0])
    assert (window[0, 30:] == -7.0).all()
    np.testing.assert_array_equal(window[1, :60].numpy(), arrays[1][20:80])
    assert (window[1, 60:] == -7.0).all()
    np.testing.assert_array_equal(window[2, :40].numpy(), arrays[2][10:50])


def test_sparse_boxes_read_only_those_steps_and_leave_the_rest_zero(tmp_path):
    arrays = _arrays(n=3, lengths=[300, 300, 300])
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    rows, starts = np.array([0, 1, 2]), np.array([5, 50, 0])
    boxes = (np.array([0, 0, 1, 2]), np.array([20, 100, 60, 0]), np.array([36, 116, 76, 300]))
    window, stats = pack.read(rows, starts, 128, boxes=boxes)
    expect = torch.zeros(3, 128, 3)
    for s, a, b in zip(*boxes):
        lo, hi = max(a, starts[s]), min(b, starts[s] + 128)
        expect[s, lo - starts[s] : hi - starts[s]] = torch.from_numpy(arrays[rows[s]][lo:hi])
    torch.testing.assert_close(window, expect, rtol=0, atol=0)
    assert stats.bytes_read == (16 + 16 + 16 + 128) * 3 * 4


def test_adjacent_patches_are_one_read(tmp_path):
    pack = series_pack(_dataset(tmp_path, _arrays(n=2, lengths=[256, 256])), "x")
    boxes = (np.zeros(4, np.int64), np.array([0, 16, 32, 100]), np.array([16, 32, 48, 116]))
    _, stats = pack.read(
        np.array([0, 1]), np.array([0, 0]), 128, boxes=(np.r_[boxes[0], 1], np.r_[boxes[1], 0], np.r_[boxes[2], 128])
    )
    assert stats.reads == 3


def test_merge_joins_overlapping_and_touching_ranges_within_a_row_only():
    sample = np.array([0, 0, 0, 1, 1])
    t0 = np.array([30, 0, 10, 0, 5])
    t1 = np.array([40, 10, 20, 5, 9])
    s, a, b = _merge(sample, t0, t1)
    assert (s.tolist(), a.tolist(), b.tolist()) == ([0, 0, 1], [0, 30, 0], [20, 40, 9])


def test_the_pack_is_built_once_and_a_rewritten_store_gets_a_new_one(tmp_path):
    from loguru import logger

    messages = []
    sink = logger.add(messages.append, level="INFO")
    try:
        ds = _dataset(tmp_path, _arrays())
        series_pack(ds, "x")
        assert any("SERIES PACK" in str(m) for m in messages)
        messages.clear()
        series_pack(ds, "x")
        assert not any("SERIES PACK" in str(m) for m in messages)
    finally:
        logger.remove(sink)
    assert len(list((tmp_path / "cache").glob("_series.x.*.bin"))) == 1


class _SharedProbe:
    def __len__(self):
        return 2

    def __getitem__(self, i):
        from stable_datasets.storage.series_pack import handoff_empty

        return handoff_empty((4, 3), torch.float32).is_shared(), handoff_empty(
            (4, 3), torch.float32, share=False
        ).is_shared()


def test_a_batch_is_allocated_in_shared_memory_only_inside_a_worker_and_only_when_asked():
    from stable_datasets.storage.series_pack import handoff_empty

    assert not handoff_empty((4, 3), torch.float32).is_shared()
    loader = torch.utils.data.DataLoader(_SharedProbe(), batch_size=None, num_workers=1)
    assert list(loader) == [[True, False]] * 2


def test_read_into_preallocated_out_buffer_matches_fresh_read(tmp_path):
    arrays = _arrays(lengths=[30, 80, 50, 200])
    pack = series_pack(_dataset(tmp_path, arrays), "x")
    rows = np.array([0, 1, 2, 3])
    starts = np.array([0, 20, 10, 50])
    expect, _ = pack.read(rows, starts, 64, pad_value=-3.0)
    out = torch.full((4, 64, 3), 99.0, dtype=torch.float32)
    got, _ = pack.read(rows, starts, 64, pad_value=-3.0, out=out)
    assert got is out
    torch.testing.assert_close(got, expect, rtol=0, atol=0)


# ---- Sharded & chunk-compressed SeriesPack tests --------------------------------------------------------------


@pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
def test_single_shard_write_open_metadata_and_read(tmp_path, compression):
    arrays = _arrays(n=5, c=4, lengths=[50, 128, 129, 300, 512])
    arrays[2][10:25, 1] = np.nan
    root = tmp_path / f"pack_{compression or 'raw'}"
    pack = SeriesPack.write(root, arrays, compression=compression, chunk_len=64)

    assert pack.num_series == 5 and len(pack) == 5
    assert pack.channels == 4 and pack.dtype == np.dtype(np.float32)
    assert pack.compression == compression
    assert pack.chunk_len == (64 if compression is not None else None)
    assert isinstance(pack.record_index, RecordIndex)
    np.testing.assert_array_equal(pack.lengths(), [50, 128, 129, 300, 512])
    np.testing.assert_array_equal(pack.lengths([4, 0, 2]), [512, 50, 129])

    reopened = SeriesPack.open(root)
    rows = np.array([0, 2, 4, 1])
    starts = np.array([10, 0, 100, 64])
    win, stats = reopened.read(rows, starts, 150, pad_value=-5.0)
    assert win.shape == (4, 150, 4) and win.dtype == torch.float32
    assert isinstance(stats, ReadStats)
    for i, (r, s) in enumerate(zip(rows.tolist(), starts.tolist())):
        valid = min(150, max(0, len(arrays[r]) - s))
        np.testing.assert_array_equal(win[i, :valid].numpy(), arrays[r][s : s + valid])
        if valid < 150:
            assert (win[i, valid:] == -5.0).all()


@pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
def test_multi_shard_writer_and_relocated_open(tmp_path, compression):
    day1 = _arrays(n=4, c=5, lengths=[100, 250, 64, 130])
    day2 = _arrays(n=3, c=5, lengths=[300, 40, 200])
    day3 = _arrays(n=2, c=5, lengths=[512, 128])
    all_arrays = day1 + day2 + day3

    root = tmp_path / "sharded"
    with SeriesPackWriter(root, dtype="float32", compression=compression, chunk_len=64) as w:
        assert w.add_shard(day1, name="day_01.bin") == 0
        assert w.add_shard(day2, name="day_02.bin") == 1
        assert w.add_shard(day3, name="day_03.bin") == 2

    pack = SeriesPack.open(root)
    assert pack.num_series == len(all_arrays)
    assert len(pack.files) == 3
    np.testing.assert_array_equal(pack.record_index.columns["fid"], [0, 0, 0, 0, 1, 1, 1, 2, 2])

    rows = np.array([0, 4, 7, 2, 6, 8])
    starts = np.array([20, 50, 100, 0, 150, 30])
    win, _ = pack.read(rows, starts, 96, pad_value=-1.0)
    for i, (r, s) in enumerate(zip(rows.tolist(), starts.tolist())):
        valid = min(96, max(0, len(all_arrays[r]) - s))
        np.testing.assert_array_equal(win[i, :valid].numpy(), all_arrays[r][s : s + valid])

    # Moving the pack directory locally keeps SeriesPack.open working without rewriting _index.
    moved = tmp_path / "relocated"
    shutil.move(str(root), str(moved))
    moved_pack = SeriesPack.open(moved)
    win2, _ = moved_pack.read(rows, starts, 96, pad_value=-1.0)
    torch.testing.assert_close(win2, win, rtol=0, atol=0)


def test_write_mapping_creates_named_shards(tmp_path):
    a = _arrays(n=2, c=2, lengths=[100, 120])
    b = _arrays(n=2, c=2, lengths=[80, 90])
    pack = SeriesPack.write(tmp_path / "map_pack", {"m1.bin": a, "m2.bin": b}, compression="zstd", chunk_len=32)
    assert [p.endswith(n) for p, n in zip(pack.files, ["m1.bin", "m2.bin"])] == [True, True]
    win, _ = pack.read([0, 3], 10, 40)
    np.testing.assert_array_equal(win[0].numpy(), a[0][10:50])
    np.testing.assert_array_equal(win[1].numpy(), b[1][10:50])


@pytest.mark.parametrize("compression", ["zstd", "lz4"])
def test_forward_filled_series_compress_strongly_and_read_only_touched_chunks(tmp_path, compression):
    rng = np.random.default_rng(7)
    t_steps, n_ch = 16_384, 9
    # Forward-filled step series (constant runs of ~256 steps per channel)
    series_list = []
    for _ in range(4):
        arr = np.empty((t_steps, n_ch), dtype=np.float32)
        for ch in range(n_ch):
            vals = rng.standard_normal(t_steps // 256).astype(np.float32)
            arr[:, ch] = np.repeat(vals, 256)
        series_list.append(arr)

    root = tmp_path / f"ffill_{compression}"
    pack = SeriesPack.write(root, series_list, compression=compression, chunk_len=1024)
    raw_bytes = sum(a.nbytes for a in series_list)
    shard_bytes = (root / "shard_00000.bin").stat().st_size
    assert shard_bytes < raw_bytes * 0.25

    spy = _SpyByteSource(LocalSource(pack.files))
    spy_pack = SeriesPack.open(pack.record_index, source=spy)
    # Request a 500-step window strictly inside chunk 5 of series 1 and chunks 2..3 of series 3
    win, stats = spy_pack.read([1, 3], [5 * 1024 + 100, 2 * 1024 + 900], 500)
    assert len(spy.calls) == 1  # single coalesced ByteSource.read_ranges call
    assert len(spy.calls[0][0]) == 3  # 1 chunk for series 1 + 2 chunks for series 3
    assert stats.bytes_read < shard_bytes * 0.25  # zero whole-file read/decompression
    assert stats.reads == 2  # adjacent chunks of series 3 coalesce into 1 read
    np.testing.assert_array_equal(win[0].numpy(), series_list[1][5 * 1024 + 100 : 5 * 1024 + 600])
    np.testing.assert_array_equal(win[1].numpy(), series_list[3][2 * 1024 + 900 : 2 * 1024 + 1400])


@pytest.mark.parametrize("compression", ["zstd", "lz4"])
def test_duplicate_rows_in_batch_fetch_each_chunk_once(tmp_path, compression):
    arrays = _arrays(n=2, c=3, lengths=[512, 512])
    pack = SeriesPack.write(tmp_path / f"dup_{compression}", arrays, compression=compression, chunk_len=64)
    spy = _SpyByteSource(LocalSource(pack.files))
    spy_pack = SeriesPack.open(pack.record_index, source=spy)

    win, _ = spy_pack.read([1, 1, 1], [10, 20, 30], 40)
    assert len(spy.calls) == 1
    # All three windows lie in chunks 0 and 1 of row 1 -> at most 2 unique chunks fetched
    assert len(spy.calls[0][0]) == 2
    for i, s in enumerate([10, 20, 30]):
        np.testing.assert_array_equal(win[i].numpy(), arrays[1][s : s + 40])


@pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
def test_shared_start_and_channel_subsetting_and_out_buffer(tmp_path, compression):
    arrays = _arrays(n=4, c=6, lengths=[200, 250, 180, 300])
    pack = SeriesPack.write(tmp_path / f"ch_{compression or 'raw'}", arrays, compression=compression, chunk_len=64)

    rows = [3, 0, 2]
    ch = [4, 1, -1]  # negative index resolves to 5
    win, _ = pack.read(rows, 40, 80, channels=ch)
    assert win.shape == (3, 80, 3)
    for i, r in enumerate(rows):
        np.testing.assert_array_equal(win[i].numpy(), arrays[r][40:120][:, [4, 1, 5]])

    # Pre-allocated out buffer with channels subset
    out = torch.full((3, 80, 3), -99.0, dtype=torch.float32)
    got, _ = pack.read(rows, 40, 80, channels=ch, out=out)
    assert got is out
    torch.testing.assert_close(got, win, rtol=0, atol=0)

    # Empty channels subset
    empty_ch, stats = pack.read(rows, 40, 80, channels=[])
    assert empty_ch.shape == (3, 80, 0) and stats.bytes_read == 0

    # Full channels in order takes zero-copy fast path
    full_ch, _ = pack.read(rows, 40, 80, channels=list(range(6)))
    full_direct, _ = pack.read(rows, 40, 80)
    torch.testing.assert_close(full_ch, full_direct, rtol=0, atol=0)

    with pytest.raises(IndexError, match="channel"):
        pack.read(rows, 40, 80, channels=[6])


@pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
def test_sources_local_cached_and_object_store(tmp_path, compression):
    obstore = pytest.importorskip("obstore")

    s0 = _arrays(n=3, c=4, lengths=[150, 200, 90])
    s1 = _arrays(n=2, c=4, lengths=[300, 120])
    root = tmp_path / f"src_{compression or 'raw'}"
    pack = SeriesPack.write(root, {"a.bin": s0, "b.bin": s1}, compression=compression, chunk_len=64)

    rows = [0, 3, 4, 2]
    starts = [10, 120, 50, 70]
    expect, _ = pack.read(rows, starts, 60, pad_value=-2.0)

    # 1. Explicit LocalSource
    local_pack = SeriesPack.open(pack.record_index, source=LocalSource(pack.files))
    got_local, _ = local_pack.read(rows, starts, 60, pad_value=-2.0)
    torch.testing.assert_close(got_local, expect, rtol=0, atol=0)

    # 2. Mock ObjectSource over obstore.store.MemoryStore + RecordIndex.upload / open_remote
    mem = obstore.store.MemoryStore()
    pack.record_index.upload("pack_remote", store=mem)
    remote_idx = RecordIndex.open_remote("pack_remote", store=mem)
    obj_src = ObjectSource(remote_idx.files, store=mem)
    try:
        obj_pack = SeriesPack.open(remote_idx, source=obj_src)
        got_obj, _ = obj_pack.read(rows, starts, 60, pad_value=-2.0)
        torch.testing.assert_close(got_obj, expect, rtol=0, atol=0)

        # 3. CachedSource (block mode) wrapping ObjectSource
        cache_dir = tmp_path / f"cache_{compression or 'raw'}"
        cached_src = CachedSource(obj_src, str(cache_dir), cache_limit="16MB", block_size=4096)
        cached_pack = SeriesPack.open(remote_idx, source=cached_src)
        got_c1, _ = cached_pack.read(rows, starts, 60, pad_value=-2.0)
        got_c2, _ = cached_pack.read(rows, starts, 60, pad_value=-2.0)
        torch.testing.assert_close(got_c1, expect, rtol=0, atol=0)
        torch.testing.assert_close(got_c2, expect, rtol=0, atol=0)
        assert cached_src.stats().hits > 0
        cached_src.close()
    finally:
        obj_src.close()

    # 4. Minimal ByteSource (read_ranges only)
    spy = _SpyByteSource(LocalSource(pack.files))
    spy_pack = SeriesPack.open(pack.record_index, source=spy)
    got_spy, _ = spy_pack.read(rows, starts, 60, pad_value=-2.0)
    torch.testing.assert_close(got_spy, expect, rtol=0, atol=0)
    assert len(spy.calls) == 1


@pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
def test_boundary_short_empty_and_variable_length_series(tmp_path, compression):
    rng = np.random.default_rng(11)
    # T = 0 (empty), 1, 63 (< chunk_len), 64 (== chunk_len), 65 (chunk_len + 1), 128 (2 * chunk_len)
    lengths = [0, 1, 63, 64, 65, 128]
    arrays = [rng.standard_normal((t, 3)).astype(np.float32) for t in lengths]
    pack = SeriesPack.write(tmp_path / f"edge_{compression or 'raw'}", arrays, compression=compression, chunk_len=64)

    # Window starting at 0 across all boundary lengths
    win, _ = pack.read(list(range(len(lengths))), 0, 70, pad_value=-9.0)
    for i, a in enumerate(arrays):
        t = len(a)
        valid = min(70, t)
        if valid:
            np.testing.assert_array_equal(win[i, :valid].numpy(), a[:valid])
        if valid < 70:
            assert (win[i, valid:] == -9.0).all()

    # Window starting at or strictly past series end -> all pad_value, zero bytes read
    past, stats = pack.read([0, 1, 2], [0, 5, 100], 16, pad_value=3.5)
    assert (past == 3.5).all() and stats.bytes_read == 0 and stats.reads == 0

    # Empty rows batch and zero-length window
    empty_b, stats_b = pack.read([], [], 16)
    assert empty_b.shape == (0, 16, 3) and stats_b == ReadStats(0, 0, 0)
    empty_t, stats_t = pack.read([3, 4], [0, 0], 0)
    assert empty_t.shape == (2, 0, 3) and stats_t.bytes_read == 0


@pytest.mark.parametrize("compression", [None, "zstd", "lz4"])
def test_1d_and_3d_trailing_shapes_and_dtypes(tmp_path, compression):
    rng = np.random.default_rng(13)
    arr_1d = [rng.standard_normal(t).astype(np.float64) for t in (40, 100)]
    p1 = SeriesPack.write(tmp_path / f"p1_{compression or 'raw'}", arr_1d, compression=compression, chunk_len=32)
    assert p1.channels is None and p1.trailing == () and p1.dtype == np.dtype(np.float64)
    w1, _ = p1.read([0, 1], [5, 20], 50, pad_value=0.0)
    assert w1.shape == (2, 50) and w1.dtype == torch.float64
    np.testing.assert_array_equal(w1[0, :35].numpy(), arr_1d[0][5:40])
    np.testing.assert_array_equal(w1[1].numpy(), arr_1d[1][20:70])
    with pytest.raises(ValueError, match="channels"):
        p1.read([0], 0, 10, channels=[0])

    arr_3d = [rng.integers(-100, 100, size=(t, 2, 3), dtype=np.int16) for t in (80, 50)]
    p3 = SeriesPack.write(tmp_path / f"p3_{compression or 'raw'}", arr_3d, compression=compression, chunk_len=32)
    assert p3.channels == 2 and p3.trailing == (2, 3) and p3.dtype == np.dtype(np.int16)
    w3, _ = p3.read([0, 1], [10, 0], 40, channels=[1])
    assert w3.shape == (2, 40, 1, 3) and w3.dtype == torch.int16
    np.testing.assert_array_equal(w3[0].numpy(), arr_3d[0][10:50, 1:2, :])
    np.testing.assert_array_equal(w3[1].numpy(), arr_3d[1][0:40, 1:2, :])


@pytest.mark.parametrize("compression", ["zstd", "lz4"])
def test_sparse_boxes_on_compressed_pack(tmp_path, compression):
    arrays = _arrays(n=2, c=3, lengths=[256, 256])
    pack = SeriesPack.write(tmp_path / f"box_{compression}", arrays, compression=compression, chunk_len=32)
    rows, starts = np.array([0, 1]), np.array([10, 40])
    # Single box on sample 0, two boxes on sample 1
    boxes = (np.array([0, 1, 1]), np.array([20, 45, 130]), np.array([35, 70, 150]))
    win, _ = pack.read(rows, starts, 128, boxes=boxes)
    expect = torch.zeros(2, 128, 3)
    for s, a, b in zip(*boxes):
        lo, hi = max(a, starts[s]), min(b, starts[s] + 128)
        expect[s, lo - starts[s] : hi - starts[s]] = torch.from_numpy(arrays[rows[s]][lo:hi])
    torch.testing.assert_close(win, expect, rtol=0, atol=0)


class _PackWorkerDataset:
    def __init__(self, pack: SeriesPack):
        self.pack = pack

    def __len__(self):
        return 2

    def __getitem__(self, i):
        w_shared, _ = self.pack.read([0, 1], [i * 10, i * 5], 32, share=True)
        w_plain, _ = self.pack.read([0, 1], [i * 10, i * 5], 32, share=False)
        return w_shared.is_shared(), w_plain.is_shared(), w_shared


def test_pin_and_share_and_pickle_across_dataloader_workers(tmp_path, monkeypatch):
    arrays = _arrays(n=3, c=4, lengths=[128, 128, 128])
    pack = SeriesPack.write(tmp_path / "mp_pack", arrays, compression="zstd", chunk_len=32)

    # Pickle round-trip preserves metadata and reads identically
    restored = pickle.loads(pickle.dumps(pack))
    w0, _ = pack.read([0, 2], 16, 48)
    w1, _ = restored.read([0, 2], 16, 48)
    torch.testing.assert_close(w0, w1, rtol=0, atol=0)

    # share=True allocates in shared memory inside DataLoader workers
    loader = torch.utils.data.DataLoader(_PackWorkerDataset(pack), batch_size=None, num_workers=1)
    for idx, (is_sh, is_pl, tensor) in enumerate(loader):
        assert is_sh is True and is_pl is False
        np.testing.assert_array_equal(tensor[0].numpy(), arrays[0][idx * 10 : idx * 10 + 32])
        np.testing.assert_array_equal(tensor[1].numpy(), arrays[1][idx * 5 : idx * 5 + 32])

    # pin=True plumbing (real pin_memory on CUDA, verified kwarg forwarding on CPU-only hosts)
    if torch.cuda.is_available():
        pinned, _ = pack.read([0, 1], 0, 32, pin=True)
        assert pinned.is_pinned()
    else:
        seen = {}
        from stable_datasets.storage import series_pack as sp_mod

        orig = sp_mod.handoff_empty

        def _capture(shape, dtype, *, pin=False, share=True):
            seen["pin"] = pin
            seen["share"] = share
            return orig(shape, dtype, pin=False, share=share)

        monkeypatch.setattr(sp_mod, "handoff_empty", _capture)
        got, _ = pack.read([0, 1], 0, 32, pin=True, share=False)
        assert seen == {"pin": True, "share": False}
        np.testing.assert_array_equal(got[0].numpy(), arrays[0][:32])


def test_writer_and_reader_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="compression"):
        SeriesPackWriter(tmp_path / "bad_c", compression="brotli")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_len"):
        SeriesPackWriter(tmp_path / "bad_cl", compression="zstd", chunk_len=0)

    arrays = _arrays(n=2, c=3, lengths=[20, 20])
    pack_dir = tmp_path / "valid"
    SeriesPack.write(pack_dir, arrays)
    with pytest.raises(FileExistsError):
        SeriesPack.write(pack_dir, arrays)
    # overwrite=True succeeds
    pack = SeriesPack.write(pack_dir, arrays, overwrite=True)

    with pytest.raises(IndexError):
        pack.read([5], 0, 10)
    with pytest.raises(ValueError, match="starts"):
        pack.read([0, 1], [0], 10)
    with pytest.raises(ValueError, match="non-negative"):
        pack.read([0], -1, 10)
    with pytest.raises(ValueError, match="length"):
        pack.read([0], 0, -5)
    with pytest.raises(ValueError, match="duplicate shard name"):
        with SeriesPackWriter(tmp_path / "dup_name") as w:
            w.add_shard(arrays, name="s.bin")
            w.add_shard(arrays, name="s.bin")
    with pytest.raises(ValueError, match="trailing"):
        SeriesPack.write(tmp_path / "bad_shape", [np.zeros((10, 3), np.float32), np.zeros((10, 4), np.float32)])


@pytest.mark.parametrize("compression", [None, "zstd"])
def test_extra_columns_and_readonly_index_property(tmp_path, compression):
    s0 = _arrays(n=3, c=4, lengths=[80, 120, 64])
    s1 = _arrays(n=2, c=4, lengths=[96, 50])
    day_id = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    ticker_id = np.array([10, 20, 30, 10, 40], dtype=np.int64)
    first_row = np.array([0, 5, 12, 0, 3], dtype=np.int32)

    root = tmp_path / f"extra_{compression or 'raw'}"
    with SeriesPackWriter(root, dtype="float32", compression=compression, chunk_len=32) as w:
        w.add_shard(s0, name="day0.bin")
        w.add_shard(s1, name="day1.bin")
        pack = w.finalize(extra_columns={"day_id": day_id, "ticker_id": ticker_id, "first_row": first_row})

    # pack.index is a clean public read-only property aliasing record_index
    assert pack.index is pack.record_index
    with pytest.raises(AttributeError):
        pack.index = pack.record_index  # type: ignore[misc]

    for target in (pack, SeriesPack.open(root), pickle.loads(pickle.dumps(pack))):
        assert isinstance(target.index.columns["day_id"], np.memmap)
        assert not target.index.columns["day_id"].flags.writeable
        np.testing.assert_array_equal(target.index.columns["day_id"], day_id)
        np.testing.assert_array_equal(target.index.columns["ticker_id"], ticker_id)
        np.testing.assert_array_equal(target.index.columns["first_row"], first_row)

    # SeriesPack.write also forwards extra_columns
    one_shot = SeriesPack.write(
        tmp_path / f"oneshot_{compression or 'raw'}",
        s0,
        compression=compression,
        chunk_len=32,
        extra_columns={"day_id": np.array([7, 7, 7], dtype=np.int32)},
    )
    np.testing.assert_array_equal(one_shot.index.columns["day_id"], [7, 7, 7])

    # Validation errors for extra_columns
    for bad_name in ("fid", "pos", "t", "chunk_offsets", "meta", "bad/name", ""):
        with pytest.raises(ValueError):
            SeriesPack.write(
                tmp_path / f"bad_col_{abs(hash(bad_name))}",
                s0,
                extra_columns={bad_name: np.zeros(3, np.int64)},
            )
    with pytest.raises(ValueError, match="length"):
        SeriesPack.write(tmp_path / "bad_len", s0, extra_columns={"day_id": np.zeros(2, np.int64)})
    with pytest.raises(ValueError, match="1D"):
        SeriesPack.write(tmp_path / "bad_ndim", s0, extra_columns={"day_id": np.zeros((3, 2), np.int64)})


@pytest.mark.parametrize("compression", [None, "zstd"])
def test_staged_and_published_pack_is_relocatable(tmp_path, compression):
    s0 = _arrays(n=3, c=4, lengths=[90, 120, 64])
    s1 = _arrays(n=2, c=4, lengths=[110, 80])
    all_series = s0 + s1

    # Stage a parent store directory containing a SeriesPack, then publish atomically
    stage_parent = tmp_path / f".store.stage.{compression or 'raw'}"
    stage_pack = stage_parent / "pack"
    with SeriesPackWriter(stage_pack, dtype="float32", compression=compression, chunk_len=32) as w:
        w.add_shard(s0, name="day0.bin")
        w.add_shard(s1, name="day1.bin")
        w.finalize()

    # On-disk index meta stores relative shard names (no staging path baked in)
    raw_meta = json.loads((stage_pack / "_index" / "meta.json").read_text())
    assert raw_meta["files"] == ["day0.bin", "day1.bin"]
    assert raw_meta["files_base"] == ".."

    final_parent = tmp_path / f"store_{compression or 'raw'}"
    atomic_publish_dir(stage_parent, final_parent)
    assert not stage_parent.exists()

    published_pack_dir = final_parent / "pack"
    pack = SeriesPack.open(published_pack_dir)
    expected_files = [str(published_pack_dir / "day0.bin"), str(published_pack_dir / "day1.bin")]
    assert pack.index.files == expected_files
    assert pack.files == expected_files

    # Opening directly from pack.index (and unpickled pack.index) reads from the published location
    rows, starts, length = [0, 3, 4], [10, 20, 5], 40
    expected = torch.from_numpy(np.stack([all_series[r][s : s + length] for r, s in zip(rows, starts)]))
    for reopened in (
        SeriesPack.open(pack.index),
        SeriesPack.open(pickle.loads(pickle.dumps(pack.index))),
        SeriesPack.open(published_pack_dir / "_index"),
    ):
        got, _ = reopened.read(rows, starts, length)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    # Moving the published directory again still keeps pack.index.files & upload working
    moved_parent = tmp_path / f"moved_{compression or 'raw'}"
    shutil.move(str(final_parent), str(moved_parent))
    moved_pack = SeriesPack.open(moved_parent / "pack")
    assert moved_pack.index.files == [str(moved_parent / "pack" / "day0.bin"), str(moved_parent / "pack" / "day1.bin")]
    got_moved, _ = SeriesPack.open(moved_pack.index).read(rows, starts, length)
    torch.testing.assert_close(got_moved, expected, rtol=0, atol=0)

    # RecordIndex.upload + open_remote also works cleanly on a relocated pack (and strips files_base remotely)
    obstore = pytest.importorskip("obstore")
    mem = obstore.store.MemoryStore()
    moved_pack.index.upload(f"reloc_{compression or 'raw'}", store=mem)
    remote_idx = RecordIndex.open_remote(f"reloc_{compression or 'raw'}", store=mem)
    assert "files_base" not in remote_idx.meta
    assert remote_idx.files == [f"reloc_{compression or 'raw'}/day0.bin", f"reloc_{compression or 'raw'}/day1.bin"]
    obj_src = ObjectSource(remote_idx.files, store=mem)
    try:
        got_remote, _ = SeriesPack.open(remote_idx, source=obj_src).read(rows, starts, length)
        torch.testing.assert_close(got_remote, expected, rtol=0, atol=0)
    finally:
        obj_src.close()
