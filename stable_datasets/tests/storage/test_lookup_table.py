"""``LookupTable`` and ``Vocab``: read-only ``MAP_SHARED`` exact and as-of lookups."""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle

import numpy as np
import pytest

from stable_datasets.storage import LookupTable, Vocab


def _brute_asof(groups, keys, values, qg, qk, fill_value):
    """Reference oracle for as-of lookup."""
    by_g: dict[int, list[tuple[int, np.ndarray]]] = {}
    for g, k, v in zip(groups.tolist(), keys.tolist(), values):
        by_g.setdefault(g, []).append((k, v))
    for g in by_g:
        by_g[g].sort(key=lambda p: p[0])
    out = np.full((len(qg), *values.shape[1:]), fill_value, dtype=values.dtype)
    for i, (g, k) in enumerate(zip(qg.tolist(), qk.tolist())):
        rows = by_g.get(g)
        if not rows:
            continue
        best = None
        for rk, rv in rows:
            if rk <= k:
                best = rv
            else:
                break
        if best is not None:
            out[i] = best
    return out


def _brute_exact(groups, keys, values, qg, qk, fill_value):
    """Reference oracle for exact lookup."""
    mapping = {(int(g), int(k)): v for g, k, v in zip(groups.tolist(), keys.tolist(), values)}
    out = np.full((len(qg), *values.shape[1:]), fill_value, dtype=values.dtype)
    for i, (g, k) in enumerate(zip(qg.tolist(), qk.tolist())):
        v = mapping.get((g, k))
        if v is not None:
            out[i] = v
    return out


def test_exact_and_asof_2d_float32_unsorted_input(tmp_path):
    # Intentionally unsorted groups and keys, including negative group IDs and keys.
    groups = np.array([20, -5, 20, 10, -5, 20, 10], dtype=np.int64)
    keys = np.array([300, 50, 100, 20, -10, 200, 40], dtype=np.int64)
    values = np.array(
        [
            [20.3, 3.0],
            [-5.5, 5.0],
            [20.1, 1.0],
            [10.2, 2.0],
            [-5.0, 0.0],
            [20.2, np.nan],  # stored NaN must be preserved distinctly from fill_value
            [10.4, 4.0],
        ],
        dtype=np.float32,
    )

    root = tmp_path / "tbl"
    tbl = LookupTable.write(root, groups, keys, values)
    assert len(tbl) == 7 and tbl.num_entries == 7 and tbl.num_groups == 3
    assert tbl.dtype == np.dtype(np.float32) and tbl.value_dim == 2 and tbl.value_shape == (2,)
    np.testing.assert_array_equal(tbl.groups, [-5, 10, 20])

    reopened = LookupTable.open(root)
    qg = np.array([-5, -5, -5, 10, 10, 10, 20, 20, 20, 20, 99, -100, 15], dtype=np.int64)
    qk = np.array([-20, -10, 25, 19, 20, 100, 50, 150, 200, 500, 100, 0, 20], dtype=np.int64)

    got_exact = reopened.lookup(qg, qk, fill_value=-999.0)
    exp_exact = _brute_exact(groups, keys, values, qg, qk, -999.0)
    np.testing.assert_array_equal(got_exact, exp_exact)

    got_asof = reopened.lookup_asof(qg, qk, fill_value=-999.0)
    exp_asof = _brute_asof(groups, keys, values, qg, qk, -999.0)
    np.testing.assert_array_equal(got_asof, exp_asof)

    # Default fill_value=np.nan
    got_nan = reopened.lookup([99, 20], [100, 100])
    assert np.isnan(got_nan[0]).all()
    np.testing.assert_array_equal(got_nan[1], np.array([20.1, 1.0], dtype=np.float32))


def test_1d_integer_values_and_fill_value_validation(tmp_path):
    groups = np.array([1, 1, 2, 2], dtype=np.int64)
    keys = np.array([10, 30, 5, 15], dtype=np.int64)
    values = np.array([11, 13, 21, 25], dtype=np.int16)

    tbl = LookupTable.write(tmp_path / "int_tbl", groups, keys, values)
    assert tbl.dtype == np.dtype(np.int16) and tbl.value_dim is None and tbl.value_shape == ()

    got = tbl.lookup([1, 1, 2, 3], [10, 20, 15, 10], fill_value=-1)
    assert got.dtype == np.dtype(np.int16)
    np.testing.assert_array_equal(got, [11, -1, 25, -1])

    got_asof = tbl.lookup_asof([1, 1, 2, 2, 3], [5, 25, 10, 100, 10], fill_value=-1)
    assert got_asof.dtype == np.dtype(np.int16)
    np.testing.assert_array_equal(got_asof, [-1, 11, 21, 25, -1])

    with pytest.raises(ValueError, match="NaN"):
        tbl.lookup([1], [10])


def test_broadcasting_scalar_and_2d_grids(tmp_path):
    groups = np.array([0, 0, 1, 1], dtype=np.int64)
    keys = np.array([10, 20, 10, 30], dtype=np.int64)
    values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    tbl = LookupTable.write(tmp_path / "bcast", groups, keys, values)

    # Single group across many keys (hits single-group fast path)
    single_g = tbl.lookup_asof(0, np.array([5, 10, 15, 25], dtype=np.int64), fill_value=-1.0)
    np.testing.assert_array_equal(single_g, [[-1.0, -1.0], [1.0, 2.0], [1.0, 2.0], [3.0, 4.0]])

    # Many groups at one key
    single_k = tbl.lookup_asof(np.array([0, 1, 2], dtype=np.int64), 20, fill_value=-1.0)
    np.testing.assert_array_equal(single_k, [[3.0, 4.0], [5.0, 6.0], [-1.0, -1.0]])

    # 2D (decision, asset) grid
    grid_g = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
    grid_k = np.array([[10, 10, 10], [25, 25, 25]], dtype=np.int64)
    grid_out = tbl.lookup_asof(grid_g, grid_k, fill_value=0.0)
    assert grid_out.shape == (2, 3, 2)
    np.testing.assert_array_equal(grid_out[0], [[1.0, 2.0], [5.0, 6.0], [0.0, 0.0]])
    np.testing.assert_array_equal(grid_out[1], [[3.0, 4.0], [5.0, 6.0], [0.0, 0.0]])

    # Scalar + scalar
    scalar_out = tbl.lookup(1, 30)
    assert scalar_out.shape == (2,)
    np.testing.assert_array_equal(scalar_out, [7.0, 8.0])


def test_scattered_many_groups_binary_search_matches_oracle(tmp_path):
    """Triggers the >2048 distinct groups vectorized binary-search path and compares against oracle."""
    rng = np.random.default_rng(42)
    n_groups = 2600
    per_group = 6
    groups = np.repeat(np.arange(n_groups, dtype=np.int64) * 2, per_group)
    keys = np.tile(np.array([10, 20, 35, 50, 80, 100], dtype=np.int64), n_groups)
    values = rng.standard_normal((len(groups), 3)).astype(np.float32)

    tbl = LookupTable.write(tmp_path / "many_g", groups, keys, values)

    # 1 query per distinct group across 2500 groups (plus missing odd groups)
    qg = np.concatenate([np.arange(2500, dtype=np.int64) * 2, np.arange(50, dtype=np.int64) * 2 + 1])
    qk = rng.integers(0, 120, size=len(qg), dtype=np.int64)

    got_asof = tbl.lookup_asof(qg, qk, fill_value=-7.0)
    exp_asof = _brute_asof(groups, keys, values, qg, qk, -7.0)
    np.testing.assert_array_equal(got_asof, exp_asof)

    got_exact = tbl.lookup(qg, qk, fill_value=-7.0)
    exp_exact = _brute_exact(groups, keys, values, qg, qk, -7.0)
    np.testing.assert_array_equal(got_exact, exp_exact)


def test_duplicate_policies_and_empty_table_and_queries(tmp_path):
    g = np.array([1, 1, 1], dtype=np.int64)
    k = np.array([10, 10, 20], dtype=np.int64)
    v = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    with pytest.raises(ValueError, match="duplicate"):
        LookupTable.write(tmp_path / "dup_err", g, k, v)

    t_first = LookupTable.write(tmp_path / "dup_first", g, k, v, duplicate="first")
    assert len(t_first) == 2 and float(t_first.lookup(1, 10)) == 1.0

    t_last = LookupTable.write(tmp_path / "dup_last", g, k, v, duplicate="last")
    assert len(t_last) == 2 and float(t_last.lookup(1, 10)) == 2.0

    # Empty table
    empty = LookupTable.write(
        tmp_path / "empty",
        np.zeros(0, np.int64),
        np.zeros(0, np.int64),
        np.zeros((0, 3), np.float32),
    )
    assert len(empty) == 0 and empty.num_groups == 0 and empty.value_dim == 3
    res = empty.lookup_asof([0, 1], [10, 20], fill_value=-2.0)
    assert res.shape == (2, 3) and (res == -2.0).all()

    # Empty query
    res0 = t_last.lookup(np.zeros(0, np.int64), np.zeros(0, np.int64))
    assert res0.shape == (0,) and res0.dtype == np.dtype(np.float32)

    # Overwrite protection
    with pytest.raises(FileExistsError):
        LookupTable.write(tmp_path / "dup_last", g, k, v, duplicate="last")
    t_over = LookupTable.write(tmp_path / "dup_last", g, k, v, duplicate="first", overwrite=True)
    assert float(t_over.lookup(1, 10)) == 1.0


def _worker_probe(tbl: LookupTable, qg: np.ndarray, qk: np.ndarray, q) -> None:
    is_mm = isinstance(tbl.entries_index.columns["value"], np.memmap)
    readonly = not tbl.entries_index.columns["value"].flags.writeable
    has_shared_map = False
    maps_path = f"/proc/{os.getpid()}/maps"
    if os.path.exists(maps_path):
        needle = os.path.join(tbl.root, "entries", "value.npy")
        with open(maps_path) as f:
            for line in f:
                if needle in line and "r--s" in line:
                    has_shared_map = True
                    break
    exact = tbl.lookup(qg, qk, fill_value=-1.0)
    asof = tbl.lookup_asof(qg, qk, fill_value=-1.0)
    q.put((is_mm, readonly, has_shared_map, exact, asof))


def test_map_shared_readonly_pickle_and_multiprocess(tmp_path):
    rng = np.random.default_rng(99)
    n_rows = 200_000
    groups = np.repeat(np.arange(100, dtype=np.int64), n_rows // 100)
    keys = np.tile(np.arange(n_rows // 100, dtype=np.int64) * 5, 100)
    values = rng.standard_normal((n_rows, 4)).astype(np.float32)

    tbl = LookupTable.write(tmp_path / "shared_tbl", groups, keys, values)

    # Read-only MAP_SHARED memmaps and tiny pickle payload (zero data serialized)
    assert isinstance(tbl.entries_index.columns["value"], np.memmap)
    assert not tbl.entries_index.columns["value"].flags.writeable
    assert len(pickle.dumps(tbl)) < 512

    qg = np.array([0, 50, 99, 105], dtype=np.int64)
    qk = np.array([15, 17, 9999, 10], dtype=np.int64)
    exp_exact = tbl.lookup(qg, qk, fill_value=-1.0)
    exp_asof = tbl.lookup_asof(qg, qk, fill_value=-1.0)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker_probe, args=(tbl, qg, qk, q)) for _ in range(3)]
    for p in procs:
        p.start()
    results = [q.get(timeout=30) for _ in procs]
    for p in procs:
        p.join(30)
        assert p.exitcode == 0

    for is_mm, readonly, has_shared_map, exact, asof in results:
        assert is_mm and readonly
        if os.path.exists("/proc/self/maps"):
            assert has_shared_map
        np.testing.assert_array_equal(exact, exp_exact)
        np.testing.assert_array_equal(asof, exp_asof)


def test_vocab_roundtrip_encode_decode(tmp_path):
    path = tmp_path / "tickers.vocab.json"
    v = Vocab.write(path, ["MSFT", "AAPL", "GOOG"])
    assert len(v) == 3 and "AAPL" in v and "NVDA" not in v and v["AAPL"] == 1

    v2 = Vocab.open(path)
    assert v2.tokens == ("MSFT", "AAPL", "GOOG")
    assert v2.encode("GOOG") == 2 and v2.encode("MISSING") == -1
    np.testing.assert_array_equal(v2.encode(["AAPL", "NVDA", "MSFT"]), [1, -1, 0])
    grid = np.array([["GOOG", "AAPL"], ["NONE", "MSFT"]])
    np.testing.assert_array_equal(v2.encode(grid, missing=-9), [[2, 1], [-9, 0]])
    assert v2.decode(0) == "MSFT" and v2.decode(-1, missing="?") == "?"
    assert v2.decode([2, -1, 1], missing="?") == ["GOOG", "?", "AAPL"]

    with pytest.raises(ValueError, match="unique"):
        Vocab(["A", "A"])
    with pytest.raises(FileExistsError):
        Vocab.write(path, ["A"])
