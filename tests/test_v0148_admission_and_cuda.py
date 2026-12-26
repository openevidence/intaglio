"""Regression, edge-case, and contract tests for INTAGLIO v0.14.8 (1-pass CSR admission & optional CUDA)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import scipy.sparse as sp

import intaglio
from intaglio import _aj2_core as aj2
from intaglio import _cuda_backend as cb
from intaglio import fragments as fr
from intaglio._native import get_native_lib


def _sha(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype)).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _ref_from_tile_matrix(*args, **kwargs):
    """Force the pre-v0.14.8 Python admission path by disabling _try_fast_admit_csr."""
    with mock.patch.object(fr, "_try_fast_admit_csr", return_value=None):
        return fr.from_tile_matrix(*args, **kwargs)


def test_v0148_layer1_admission_bit_exact_and_edge_cases():
    """Layer-1 C++20 1-pass admission must match the Python reference bit-for-bit across
    int32/float32, int32/int64 indptr/indices, boundary 2^24 / 2^24+1, zeros, duplicates,
    negatives, fractions, NaNs, empty matrices, and NEVER mutate caller X."""
    rng = np.random.default_rng(14801)
    x = rng.poisson(0.6, size=(80, 320)).astype(np.int32)
    x[0] = 0
    x[:, 0] = 0
    x[1, 0] = 1
    X = sp.csr_matrix(x)
    D = sp.csr_matrix(
        (np.r_[X.data[:2], X.data[1:]], np.r_[X.indices[:2], X.indices[1:]], X.indptr + (X.indptr > 0)),
        shape=X.shape,
    )
    cap = 1 << 24
    xc = x.copy(); xc[1, 1] = cap; X_cap = sp.csr_matrix(xc)
    xo = x.copy(); xo[1, 1] = cap + 1; X_over = sp.csr_matrix(xo)
    X_i64 = X.copy(); X_i64.indptr = X_i64.indptr.astype(np.int64); X_i64.indices = X_i64.indices.astype(np.int64)

    cases = [
        ("int32", X, True),
        ("float32", X.astype(np.float32), True),
        ("int64_idx_ptr", X_i64, True),
        ("dense", x, False),
        ("float64", X.astype(np.float64), False),
        ("bool", X.astype(bool), False),
        ("duplicates", D, False),
        ("csc", X.tocsc(), False),
        ("empty", sp.csr_matrix((4, 6), dtype=np.int32), True),
        ("at_cap_2p24", X_cap, False),
        ("over_cap", X_over, False),
    ]
    for tag, bad_v in [("zero", 0.0), ("fraction", 1.5), ("nan", np.nan), ("neg", -1.0)]:
        c = X.astype(np.float32)
        c.data[0] = bad_v
        cases.append((tag, c, False))

    for tag, mat, expect_fast in cases:
        p = mat.shape[1]
        starts = rng.permutation(p)
        args = (["chr2"] * (p // 2) + ["chr1"] * (p - p // 2), starts, np.full(p, 500, dtype=np.int32))
        before = _sha(mat.indptr, mat.indices, mat.data) if sp.isspmatrix_csr(mat) else None
        if expect_fast:
            assert fr._try_fast_admit_csr(mat) is not None, f"Expected fast path for {tag}"
        else:
            assert fr._try_fast_admit_csr(mat) is None, f"Expected fallback for {tag}"

        res = []
        for fn in (_ref_from_tile_matrix, fr.from_tile_matrix):
            try:
                ds = fn(mat, *args)
            except ValueError as exc:
                res.append(("ERR", str(exc)))
                continue
            if sp.isspmatrix_csr(mat):
                assert _sha(mat.indptr, mat.indices, mat.data) == before, f"Caller X mutated on {tag}"
                assert not np.shares_memory(ds.X_leaf.data, mat.data)
            assert ds.X_leaf.indptr.dtype == np.int32
            assert ds.X_leaf.indices.dtype == np.int32
            res.append((
                "OK",
                _sha(ds.X_leaf.indptr, ds.X_leaf.indices, ds.X_leaf.data),
                _sha(ds.leaf_chrom_idx, ds.leaf_start_bp, ds.leaf_width_bp, ds.source_col_idx),
                ds.count_fano_scale,
                ds.count_disp_slope,
                ds.cell_nfrag.tolist(),
            ))
        assert res[0] == res[1], f"Parity mismatch on {tag}: {res[0]} vs {res[1]}"


def test_v0148_admit_assign_empty_output_and_forest_cert_parity():
    """Verify intaglio_aj2_admit_assign handles p_out=0 safely (no unsigned(0-1) underflow)
    and intaglio_aj2_forest_cert matches _support_factors exactly on disconnected graphs."""
    lib = get_native_lib()
    assert lib is not None
    rp = np.array([0, 0, 0], dtype=np.int64)
    ri = np.empty(0, dtype=np.int32)
    rx = np.empty(0, dtype=np.float32)
    cmap = np.empty(0, dtype=np.int32)
    ni_out = np.full(2, -1.0, dtype=np.float64)
    rc = int(lib.intaglio_aj2_admit_assign(
        1, 2, 0,
        int(rp.ctypes.data), int(ri.ctypes.data), int(rx.ctypes.data),
        int(cmap.ctypes.data), int(rp.ctypes.data), int(ri.ctypes.data), int(rx.ctypes.data),
        int(ni_out.ctypes.data),
    ))
    assert rc == 0 and np.all(ni_out == 0.0)

    rng = np.random.default_rng(14802)
    for n, p in [(4, 5), (25, 120), (140, 600)]:
        for dens in (0.0, 0.01, 0.08):
            X = sp.random(n, p, density=dens, format="csr", random_state=rng, dtype=np.float32)
            X.data[:] = 1.0
            X = aj2._validate_and_canonicalize(X)
            Y, C = aj2._measure_units(lib, X)
            ref = aj2._support_factors(lib, Y, C)
            got = cb.support_factors_forest(lib, X)
            assert len(got) == len(ref)
            for a, b in zip(got, ref):
                assert np.array_equal(a, b)


def test_v0148_device_contract_and_cuda_source_bundled():
    """Verify device='cpu'|'auto'|'cuda'|invalid contracts, mocked-absent CuPy fallback,
    and bundled csrc/intaglio_cuda.cu presence."""
    cu_path = Path(intaglio.__file__).with_name("csrc") / "intaglio_cuda.cu"
    assert cu_path.is_file() and "opk_load" in cu_path.read_text(encoding="utf-8")

    rng = np.random.default_rng(14803)
    X = sp.csr_matrix(rng.poisson(0.5, size=(60, 80)).astype(np.int32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * 80, np.arange(80) * 500, np.full(80, 500))

    with pytest.raises(ValueError, match="Unsupported device"):
        intaglio.fit_embedding(ds, device="tpu", compute_knn=False)

    with mock.patch.object(cb, "_import_cupy", return_value=None):
        e_cpu = intaglio.fit_embedding(ds, device="cpu", compute_knn=False, seed=0)
        e_auto = intaglio.fit_embedding(ds, device="auto", compute_knn=False, seed=0)
        assert np.array_equal(e_cpu.embedding, e_auto.embedding)
        with pytest.raises(RuntimeError, match="device='cuda'"):
            intaglio.fit_embedding(ds, device="cuda", compute_knn=False, seed=0)
