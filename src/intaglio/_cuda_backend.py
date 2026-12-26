"""Optional CUDA GPU acceleration backend for INTAGLIO's conditional spectral core.

Zero build-time CUDA/nvcc dependency and zero mandatory runtime dependency:
imports ``cupy`` lazily and compiles ``csrc/intaglio_cuda.cu`` via NVRTC with
``--fmad=false`` for strict IEEE-754 parity with the C++20/OpenMP CPU core.
"""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

_CUDA_SOURCE_CACHE: Optional[str] = None
_MODULE_CACHE: Dict[Tuple[int, int, int, int, int], Any] = {}
_CACHE_LOCK = threading.RLock()
_VALID_DEVICES = ("auto", "cpu", "cuda")


def validate_device(device: str) -> str:
    if not isinstance(device, str) or device not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {_VALID_DEVICES}.")
    return device


def _import_cupy():
    try:
        import cupy as cp  # type: ignore
    except ImportError:
        return None
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
    except Exception:
        return None
    return cp


def _cuda_source() -> str:
    global _CUDA_SOURCE_CACHE
    with _CACHE_LOCK:
        if _CUDA_SOURCE_CACHE is None:
            cu_path = Path(__file__).with_name("csrc") / "intaglio_cuda.cu"
            _CUDA_SOURCE_CACHE = cu_path.read_text(encoding="utf-8")
        return _CUDA_SOURCE_CACHE


def _word_layout(dim: int, max_count: int) -> Tuple[int, np.dtype]:
    if not (1 <= dim <= (1 << 31) - 1 and 1 <= max_count <= (1 << 24)):
        raise ValueError("Input exceeds bit-packed GPU tape envelope.")
    bits = int(dim - 1).bit_length()
    c_bits = int(max_count - 1).bit_length()
    return bits, np.dtype("u4" if (bits + c_bits) <= 32 else "u8")


def _get_module(cp: Any, bx: int, dx_bytes: int, by: int, dy_bytes: int) -> Any:
    dev_id = int(cp.cuda.runtime.getDevice())
    key = (dev_id, bx, dx_bytes, by, dy_bytes)
    src = _cuda_source()
    with _CACHE_LOCK:
        mod = _MODULE_CACHE.get(key)
        if mod is None:
            opts = (
                "--fmad=false",
                "-DAX=" + ("V" if dx_bytes == 4 else "U"),
                "-DAY=" + ("V" if dy_bytes == 4 else "U"),
                f"-DBX={bx}",
                f"-DBY={by}",
            )
            mod = cp.RawModule(code=src, options=opts)
            mod.compile()
            _MODULE_CACHE[key] = mod
        return mod


def _upload(cp: Any, arr: np.ndarray) -> Any:
    a = np.ascontiguousarray(arr)
    out = cp.empty(a.shape, dtype=a.dtype)
    if a.nbytes:
        cp.cuda.runtime.memcpy(out.data.ptr, a.ctypes.data, a.nbytes, cp.cuda.runtime.memcpyHostToDevice)
    return out


def _run_warp(fn: Any, n: int, *args: Any) -> None:
    if n > 0:
        fn(((n + 3) // 4,), (128,), (np.int32(n), *args))


def _run_scalar(fn: Any, n: int, *args: Any) -> None:
    if n > 0:
        fn(((n + 127) // 128,), (128,), (np.int32(n), *args))


def _row_segments(indptr: np.ndarray, window: int = 1 << 23):
    k = 0
    n = int(indptr.size) - 1
    while k < n:
        end = max(k + 1, int(np.searchsorted(indptr, int(indptr[k]) + window, side="right") - 1))
        yield k, end
        k = end


class CudaPackedTape:
    """Bit-packed CSR + CSC incidence tape resident in CUDA VRAM (int64 pointers, zero host transpose)."""

    def __init__(self, cp: Any, lib: Any, X: sp.csr_matrix, max_count: int) -> None:
        from ._aj2_core import _csr_ptrs, _ptr

        self.cp = cp
        self.lib = lib
        self.n, self.p = X.shape
        self.nz = int(X.nnz)
        self.max_count = int(max_count)
        self._closed = False
        self._funcs: Dict[str, Any] = {}
        try:
            bx, dx = _word_layout(self.p, self.max_count)
            by, dy = _word_layout(self.n, self.max_count)
            self.dx = dx
            self.dy = dy
            self.mod = _get_module(cp, bx, dx.itemsize, by, dy.itemsize)

            self.M = np.empty(self.p, dtype=np.float64)
            self.M2 = np.empty(self.p, dtype=np.float64)
            self.N = np.empty(self.n, dtype=np.float64)
            lib.intaglio_aj2_col_stats(self.n, self.p, *_csr_ptrs(X), *_ptr(self.M, self.M2, self.N))
            self.rp = np.ascontiguousarray(X.indptr, dtype=np.int64)
            ratio = np.divide(np.diff(self.rp), self.N, out=np.zeros(self.n, dtype=np.float64), where=self.N > 0.0)
            self.dev_r = _upload(cp, self.rp)
            self.dev_d = _upload(cp, ratio)
            self.A = cp.empty(self.nz, dtype=dx)
            self.B = cp.empty(self.nz, dtype=dy)
            df = cp.zeros(self.p, dtype=cp.int32)
            bad = cp.zeros(1, dtype=cp.uint64)

            enc = self.fn("encode")
            for s0, s1 in _row_segments(self.rp):
                p0, p1 = int(self.rp[s0]), int(self.rp[s1])
                if p1 > p0:
                    _run_warp(
                        enc, s1 - s0,
                        np.int32(self.p), np.int64(p0),
                        self.dev_r[s0:],
                        _upload(cp, X.indices[p0:p1]),
                        _upload(cp, X.data[p0:p1]),
                        self.A, df, bad,
                    )
            if int(bad.get()[0]) != 0:
                raise ValueError("Invalid CSR entry encountered during CUDA tape encoding.")

            self.cp_host = np.r_[0, np.cumsum(df.get(), dtype=np.int64)]
            self.dev_c = _upload(cp, self.cp_host)
            next_pos = self.dev_c[:-1].copy()

            span_blocks = max(1, min((self.n + 31) // 32, (64 << 20) // max(1, self.p * 12)))
            maps = cp.empty(span_blocks * self.p, dtype=cp.uint32)
            pos = cp.empty(span_blocks * self.p, dtype=cp.int64)
            fn_mark = self.fn("mark")
            fn_prefix = self.fn("prefix")
            fn_pop = self.fn("populate")
            step_rows = 32 * span_blocks
            for s0 in range(0, self.n, step_rows):
                m = min(step_rows, self.n - s0)
                blks = (m + 31) // 32
                maps[: blks * self.p].fill(0)
                _run_warp(fn_mark, m, np.int32(self.p), self.dev_r[s0:], self.A, maps)
                fn_prefix(((self.p + 127) // 128,), (128,), (np.int32(blks), np.int32(self.p), maps, pos, next_pos))
                _run_warp(fn_pop, m, np.int32(self.p), np.int32(s0), self.dev_r[s0:], self.A, maps, pos, self.B)
            del maps, pos, next_pos, df, bad

            self.row_w = cp.ones(self.n, dtype=cp.float32)
            self.col_w = cp.ones(self.p, dtype=cp.float32)
        except Exception:
            self.close()
            raise

    def fn(self, name: str) -> Any:
        f = self._funcs.get(name)
        if f is None:
            f = self.mod.get_function(name)
            self._funcs[name] = f
        return f

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for attr in ("A", "B", "dev_r", "dev_c", "dev_d", "row_w", "col_w"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self._funcs.clear()
        try:
            self.cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def set_weights(self, r: np.ndarray, c: np.ndarray) -> None:
        self.row_w = _upload(self.cp, np.ascontiguousarray(r, dtype=np.float32))
        self.col_w = _upload(self.cp, np.ascontiguousarray(c, dtype=np.float32))

    def spmm_step(self, rev: bool, k: int, x_dev: Any, y_dev: Any) -> None:
        fn = self.fn(("right" if rev else "left") + str(k))
        n_out = self.p if rev else self.n
        ptr = self.dev_c if rev else self.dev_r
        tape = self.B if rev else self.A
        _run_warp(fn, n_out, ptr, tape, self.dev_d, self.row_w, self.col_w, x_dev, y_dev)

    def extract_rows(self, rev: bool, sel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sel32 = np.ascontiguousarray(sel, dtype=np.int32)
        indptr = self.cp_host if rev else self.rp
        rp_out = np.r_[0, np.cumsum(indptr[sel32 + 1] - indptr[sel32], dtype=np.int64)]
        tot = int(rp_out[-1])
        ri_dev = self.cp.empty(tot, dtype=self.cp.int32)
        rx_dev = self.cp.empty(tot, dtype=self.cp.float32)
        if sel32.size > 0 and tot > 0:
            self.fn("extract_" + ("B" if rev else "A"))(
                (int(sel32.size),), (256,),
                (
                    np.int32(sel32.size),
                    self.dev_c if rev else self.dev_r,
                    self.B if rev else self.A,
                    self.dev_d, self.row_w, self.col_w,
                    _upload(self.cp, sel32), _upload(self.cp, rp_out),
                    ri_dev, rx_dev,
                ),
            )
        return rp_out, ri_dev.get(), rx_dev.get()


class CudaMatrixView:
    """Drop-in CSR/CSC matrix view backed by a ``CudaPackedTape`` (rev=False -> Y, rev=True -> C)."""

    def __init__(self, tape: CudaPackedTape, rev: bool) -> None:
        self.tape = tape
        self.rev = rev
        self.shape = (tape.p, tape.n) if rev else (tape.n, tape.p)
        self.nnz = tape.nz
        self.indptr = tape.cp_host if rev else tape.rp
        self.tag = "_B" if rev else "_A"

    def _args(self):
        return (
            self.tape.dev_c if self.rev else self.tape.dev_r,
            self.tape.B if self.rev else self.tape.A,
            self.tape.dev_d, self.tape.row_w, self.tape.col_w,
        )

    def set_weights(self, r: np.ndarray, c: np.ndarray) -> None:
        if self.rev:
            self.tape.set_weights(c, r)
        else:
            self.tape.set_weights(r, c)

    def measures(self, pairs: bool = False) -> Tuple[np.ndarray, ...]:
        cp = self.tape.cp
        n = self.shape[0]
        m2 = cp.empty(n, dtype=cp.float64)
        m4 = cp.empty(n, dtype=cp.float64)
        pr = cp.empty(n, dtype=cp.float64) if pairs else None
        _run_scalar(self.tape.fn("moments" + self.tag), n, *self._args(), m2, m4, pr if pairs else np.uint64(0))
        return (m2.get(), m4.get(), pr.get()) if pairs else (m2.get(), m4.get())

    def m24(self) -> Tuple[np.ndarray, np.ndarray]:
        m2, m4 = self.measures(pairs=False)
        return m2, m4

    def rowsums(self, w2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cp = self.tape.cp
        n = self.shape[0]
        u = cp.empty(n, dtype=cp.float64)
        v = cp.empty(n, dtype=cp.float64)
        _run_warp(self.tape.fn("sums" + self.tag), n, *self._args(), _upload(cp, np.ascontiguousarray(w2, dtype=np.float64)), u, v)
        return u.get(), v.get()

    def mm_f64(self, R: np.ndarray) -> np.ndarray:
        cp = self.tape.cp
        Rc = np.ascontiguousarray(R, dtype=np.float64)
        n, _ = self.shape
        w = int(Rc.shape[1])
        if w == 0:
            return np.empty((n, 0), dtype=np.float64)
        out = cp.empty((n, w), dtype=np.float64)
        self.tape.fn("scaled" + self.tag)(
            ((n + 7) // 8, (w + 15) // 16), (16, 8),
            (np.int32(n), *self._args(), np.int32(w), _upload(cp, Rc), out),
        )
        return out.get()

    def __matmul__(self, other: Any) -> Any:
        if not sp.isspmatrix_csr(other):
            return self.mm_f64(np.asarray(other, dtype=np.float64))
        K = other
        if not (K.has_canonical_format and K.indptr.size == self.shape[1] + 1 and np.array_equal(K.indptr, np.arange(self.shape[1] + 1))):
            return sp.csr_matrix(self.mm_f64(K.toarray()))
        cp = self.tape.cp
        n = self.shape[0]
        d = int(K.shape[1])
        out = cp.zeros((n, d), dtype=cp.float64)
        _run_scalar(
            self.tape.fn("grouped" + self.tag), n,
            *self._args(), np.int32(d),
            _upload(cp, np.ascontiguousarray(K.indices, dtype=np.int32)),
            _upload(cp, np.ascontiguousarray(K.data, dtype=np.float64)),
            out,
        )
        return sp.csr_matrix(out.get())

    def refresh(self, lib: Any, J: np.ndarray, H: np.ndarray, diag: np.ndarray, y: np.ndarray) -> None:
        from ._aj2_core import _ptr

        n, p = self.shape
        r = int(J.shape[1])
        eps = float(np.finfo(np.float64).eps)
        u = eps * (float(p) + 2.0 * r + 4.0)
        g = (np.abs(J) @ diag) / (1.0 - eps * (2.0 * r + 4.0))
        ix = np.flatnonzero((~(y >= 0.0)) | ((g > 0.0) & (u * (2.0 * y + 8.0 * g * g) >= math.sqrt(eps) * (1.0 - u) * y)))
        if ix.size == 0:
            return
        lens = self.indptr[ix + 1] - self.indptr[ix]
        prefix = np.r_[0, np.cumsum(lens, dtype=np.int64)]
        k = 0
        while k < ix.size:
            end = max(k + 1, int(np.searchsorted(prefix, prefix[k] + (1 << 23), side="right") - 1))
            part = ix[k:end]
            rp_s, ri_s, rx_s = self.tape.extract_rows(self.rev, part)
            Jc = np.ascontiguousarray(J[part], dtype=np.float64)
            yp = np.ascontiguousarray(y[part], dtype=np.float64)
            lib.intaglio_aj2_refresh(int(part.size), p, r, *_ptr(rp_s, ri_s, rx_s, Jc, H, diag, yp))
            y[part] = yp
            k = end


class CudaCollision:
    """Drop-in GPU SpMM operator for ``_SpectralBase.pk`` (exact same ``one_col`` / ``dot`` contract)."""

    WIDTH = 8

    def __init__(self, tape: CudaPackedTape) -> None:
        self.tape = tape
        self.n = tape.n
        self.p = tape.p
        self.cp = tape.cp
        self._h = self.cp.empty((self.p, self.WIDTH), dtype=np.float64)
        self._y = self.cp.empty((self.n, self.WIDTH), dtype=np.float64)

    def _run(self, X: np.ndarray, k: int) -> np.ndarray:
        h = self._h.ravel()[: self.p * k].reshape(self.p, k)
        y = self._y.ravel()[: self.n * k].reshape(self.n, k)
        self.tape.spmm_step(True, k, _upload(self.cp, np.ascontiguousarray(X, dtype=np.float64)), h)
        self.tape.spmm_step(False, k, h, y)
        return y.get()

    def one_col(self, x: np.ndarray) -> np.ndarray:
        return self._run(x[:, None], 1)[:, 0]

    def dot(self, V: np.ndarray) -> np.ndarray:
        if V.shape[1] == 0:
            return V.copy()
        if V.shape[1] == 1:
            return self._run(V, 1)
        out = np.empty_like(V, dtype=np.float64)
        for j in range(0, V.shape[1], self.WIDTH):
            a = V[:, j : j + self.WIDTH]
            k = int(a.shape[1])
            if k == 1:
                out[:, j : j + 1] = self._run(a, 1)
            else:
                pad = a if k == self.WIDTH else np.pad(a, ((0, 0), (0, self.WIDTH - k)))
                out[:, j : j + k] = self._run(pad, self.WIDTH)[:, :k]
        return out


def estimate_tape_vram_bytes(n: int, p: int, nnz: int, max_count: int) -> int:
    _, dx = _word_layout(max(p, 1), max(max_count, 1))
    _, dy = _word_layout(max(n, 1), max(max_count, 1))
    tape_bytes = (dx.itemsize + dy.itemsize) * nnz
    ptr_bytes = 8 * (n + p + 2) + 12 * (n + p)
    work_bytes = 8 * 8 * (n + p) + (1 << 23) * 16 + (256 << 20)
    return int(tape_bytes + ptr_bytes + work_bytes)


def try_create_cuda_tape(lib: Any, X: sp.csr_matrix, require: bool = False) -> Optional[CudaPackedTape]:
    """Create a ``CudaPackedTape`` if CuPy + GPU + envelope + VRAM allow; raise if ``require=True``."""
    cp = _import_cupy()
    if cp is None:
        if require:
            raise RuntimeError(
                "device='cuda' requested, but CuPy / a CUDA GPU is not available. "
                "Install CuPy (e.g. `pip install intaglio-atac[cuda]`) or pass device='cpu' / device='auto'."
            )
        return None
    n, p = X.shape
    if n < 3 or p < 2 or X.nnz == 0:
        return None
    if n + p > np.iinfo(np.int32).max:
        if require:
            raise RuntimeError("device='cuda' requires n + p <= 2^31 - 1.")
        return None
    max_count = int(X.data.max())
    if max_count < 1 or max_count > (1 << 24):
        if require:
            raise RuntimeError(f"device='cuda' requires positive integer counts <= 2^24 (got max={max_count}).")
        return None
    need = estimate_tape_vram_bytes(n, p, int(X.nnz), max_count)
    try:
        free_vram, _ = cp.cuda.runtime.memGetInfo()
    except Exception as exc:
        if require:
            raise RuntimeError(f"device='cuda' failed to query CUDA memory: {exc}") from exc
        return None
    if int(free_vram) < need:
        if require:
            raise RuntimeError(
                f"Insufficient GPU VRAM for device='cuda': need ~{need / (1 << 30):.2f} GiB, "
                f"only {int(free_vram) / (1 << 30):.2f} GiB free."
            )
        return None
    try:
        return CudaPackedTape(cp, lib, X, max_count)
    except Exception as exc:
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        if require:
            raise RuntimeError(f"Failed to initialize CUDA tape: {exc}") from exc
        return None


def support_factors_forest(lib: Any, X: sp.csr_matrix) -> List[np.ndarray]:
    """Exact 2-edge-connected components via parallel 2-forest certificate (avoids host transpose C)."""
    from ._aj2_core import _make_csr_i64, _ptr, _support_factors, _transpose_csr

    n, p = X.shape
    if n == 0 or p == 0 or X.nnz == 0:
        return []
    r = X.indptr
    j = X.indices
    t = max(1, int(lib.intaglio_aj2_threads()))
    starts = np.r_[0, np.searchsorted(r, int(X.nnz) * np.arange(1, t, dtype=np.int64) // t), n].astype(np.int32)
    num = np.minimum(np.diff(r[starts]).astype(np.int64), 2 * (np.diff(starts).astype(np.int64) + p))
    offs = np.r_[0, np.cumsum(num, dtype=np.int64)]
    cnt = np.empty(n + 1, dtype=np.int32)
    cnt[0] = 0
    buf = np.empty(int(offs[-1]), dtype=np.int32)
    rc = int(lib.intaglio_aj2_forest_cert(p, t, *_ptr(starts, offs, r, j, cnt[1:], buf)))
    if rc != 0:
        return _support_factors(lib, X, _transpose_csr(lib, X))
    rp_s = np.cumsum(cnt, dtype=np.int64)
    ri_s = np.empty(int(rp_s[-1]), dtype=np.int32)
    for b0, e0, o0 in zip(starts[:-1], starts[1:], offs):
        c0, d0 = int(rp_s[b0]), int(rp_s[e0])
        if d0 > c0:
            ri_s[c0:d0] = buf[int(o0) : int(o0) + (d0 - c0)]
    Y_s = _make_csr_i64(np.ones(ri_s.size, dtype=np.float32), ri_s, rp_s, (n, p))
    C_s = _transpose_csr(lib, Y_s)
    return _support_factors(lib, Y_s, C_s)


def block_eigs_gpu(
    lib: Any,
    tape: CudaPackedTape,
    blk_ptr: np.ndarray,
    feat_idx: np.ndarray,
    counts: np.ndarray,
    H_c: np.ndarray,
    K_c: np.ndarray,
    HJ_c: np.ndarray,
    atoms_c: np.ndarray,
    d_pair: np.ndarray,
    jacobi_cut: int = 32,
) -> np.ndarray:
    """Compute exact residual-congruence block eigenvalues from GPU CSC tape without host transpose."""
    from ._aj2_core import _ptr

    cp = tape.cp
    n_blks = int(counts.size)
    f = int(feat_idx.size)
    out_eigs = np.empty(f, dtype=np.float64)
    if n_blks == 0 or f == 0:
        return out_eigs

    c64 = counts.astype(np.int64)
    n_pairs_blk = (c64 * (c64 - 1)) // 2
    pair_off = np.r_[0, np.cumsum(n_pairs_blk, dtype=np.int64)]
    tot_pairs = int(pair_off[-1])
    pair_dots = np.empty(max(1, tot_pairs), dtype=np.float64)

    if tot_pairs > 0:
        fn_dots = tape.fn("block_pair_dots")
        chunk_pairs = 2_000_000
        b0 = 0
        while b0 < n_blks:
            if n_pairs_blk[b0] == 0:
                b0 += 1
                continue
            b1 = int(np.searchsorted(pair_off, int(pair_off[b0]) + chunk_pairs, side="right") - 1)
            b1 = max(b0 + 1, min(n_blks, b1))
            m_pairs = int(pair_off[b1] - pair_off[b0])
            if m_pairs > 0:
                pu = np.empty(m_pairs, dtype=np.int32)
                pv = np.empty(m_pairs, dtype=np.int32)
                pos = 0
                for b in range(b0, b1):
                    k = int(counts[b])
                    if k < 2:
                        continue
                    p0 = int(blk_ptr[b])
                    iu, iv = np.triu_indices(k, k=1)
                    sz = int(iu.size)
                    pu[pos : pos + sz] = feat_idx[p0 + iu]
                    pv[pos : pos + sz] = feat_idx[p0 + iv]
                    pos += sz
                d_out = cp.empty(m_pairs, dtype=cp.float64)
                fn_dots(
                    ((m_pairs + 127) // 128,), (128,),
                    (
                        np.int64(m_pairs), _upload(cp, pu), _upload(cp, pv),
                        tape.dev_c, tape.B, tape.dev_d, tape.row_w, tape.col_w, d_out,
                    ),
                )
                pair_dots[int(pair_off[b0]) : int(pair_off[b1])] = d_out.get()
                del d_out
            b0 = b1

    large_idx = np.flatnonzero(counts > jacobi_cut)
    large_off = np.zeros(n_blks, dtype=np.int64)
    tot_large = 0
    for b in large_idx:
        large_off[b] = tot_large
        tot_large += int(counts[b]) * int(counts[b])
    large_mats = np.empty(max(1, tot_large), dtype=np.float64)

    rc = int(lib.intaglio_aj2_block_eigs_from_dots(
        n_blks, int(H_c.shape[1]), jacobi_cut,
        *_ptr(blk_ptr, feat_idx, pair_off, pair_dots, H_c, K_c, HJ_c, atoms_c, d_pair, out_eigs, large_off, large_mats),
    ))
    if rc != 0:
        raise RuntimeError(f"intaglio_aj2_block_eigs_from_dots failed with code {rc}.")
    for b in large_idx:
        k = int(counts[b])
        o0 = int(large_off[b])
        p0 = int(blk_ptr[b])
        M = large_mats[o0 : o0 + k * k].reshape(k, k)
        out_eigs[p0 : p0 + k] = la.eigvalsh(M)
    return out_eigs


def opk_pass1_gpu(
    tape: CudaPackedTape,
    full_n: int,
    active_idx: Optional[np.ndarray],
    D: int,
    n_b: int,
    inv_d: np.ndarray,
    b_ids: np.ndarray,
    Z_eff: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Run exact int64-pointer OPK Pass 1 on GPU using the resident ``CudaPackedTape``."""
    cp = tape.cp
    p = tape.p
    if active_idx is not None:
        inv_use = np.ascontiguousarray(inv_d[active_idx], dtype=np.float64)
        b_use = np.ascontiguousarray(b_ids[active_idx], dtype=np.int32) if n_b > 1 else np.zeros(1, dtype=np.int32)
        z_use = np.ascontiguousarray(Z_eff[active_idx], dtype=np.float64)
    else:
        inv_use = np.ascontiguousarray(inv_d, dtype=np.float64)
        b_use = np.ascontiguousarray(b_ids, dtype=np.int32) if n_b > 1 else np.zeros(1, dtype=np.int32)
        z_use = np.ascontiguousarray(Z_eff, dtype=np.float64)

    d_sum = cp.empty(p, dtype=cp.float64)
    d_sq = cp.empty(p, dtype=cp.float64)
    d_nnz = cp.empty(p, dtype=cp.int64)
    d_W = cp.empty((p, D), dtype=cp.float64)
    d_batch = cp.zeros((n_b, p), dtype=cp.float64) if n_b > 1 else cp.empty(0, dtype=cp.float64)

    tape.fn("opk_load")(
        ((p + 3) // 4, (D + 31) // 32), (128,),
        (
            np.int32(p), np.int32(D), np.int32(n_b),
            tape.dev_c, tape.B,
            _upload(cp, inv_use), _upload(cp, b_use), _upload(cp, z_use),
            d_sum, d_sq, d_nnz, d_W, d_batch,
        ),
    )
    return d_sum.get(), d_sq.get(), d_nnz.get(), d_W.get(), (d_batch.get() if n_b > 1 else None)


def opk_pass2_gpu(
    tape: CudaPackedTape,
    full_indptr: np.ndarray,
    D: int,
    inv_d: np.ndarray,
    W_buf: np.ndarray,
    w_mean: np.ndarray,
    scale_f: np.ndarray,
    Z_eff: np.ndarray,
) -> np.ndarray:
    """Run exact int64-pointer OPK Pass 2 on GPU using the resident ``CudaPackedTape``."""
    cp = tape.cp
    n_full = int(full_indptr.size) - 1
    dev_ptr = tape.dev_r if n_full == tape.n else _upload(cp, np.ascontiguousarray(full_indptr, dtype=np.int64))
    d_out = cp.empty((n_full, D), dtype=np.float64)
    tape.fn("opk_predict")(
        ((n_full + 3) // 4, (D + 31) // 32), (128,),
        (
            np.int32(n_full), np.int32(D),
            dev_ptr, tape.A,
            _upload(cp, np.ascontiguousarray(inv_d, dtype=np.float64)),
            _upload(cp, np.ascontiguousarray(W_buf, dtype=np.float64)),
            _upload(cp, np.ascontiguousarray(w_mean, dtype=np.float64)),
            _upload(cp, np.ascontiguousarray(scale_f, dtype=np.float64)),
            _upload(cp, np.ascontiguousarray(Z_eff, dtype=np.float64)),
            d_out,
        ),
    )
    return d_out.get()
