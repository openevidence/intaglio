"""Optional CUDA GPU acceleration backend for INTAGLIO's conditional spectral core.

Zero build-time CUDA/nvcc dependency and zero mandatory runtime dependency:
imports ``cupy`` lazily and compiles ``csrc/intaglio_cuda.cu`` via NVRTC with
``--fmad=false`` for strict IEEE-754 parity with the C++20/OpenMP CPU core.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

_CUDA_SOURCE_CACHE: Optional[str] = None
_MODULE_CACHE: Dict[Tuple[int, int, int, int], Any] = {}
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
    if _CUDA_SOURCE_CACHE is None:
        cu_path = Path(__file__).with_name("csrc") / "intaglio_cuda.cu"
        _CUDA_SOURCE_CACHE = cu_path.read_text(encoding="utf-8")
    return _CUDA_SOURCE_CACHE


def _word_layout(dim: int, max_count: int) -> Tuple[int, np.dtype]:
    if not (1 <= dim <= (1 << 31) - 1 and 1 <= max_count <= (1 << 24)):
        raise ValueError("Input exceeds bit-packed GPU tape envelope.")
    bits = int(dim - 1).bit_length()
    c_bits = int(max_count - 1).bit_length()
    return bits, np.dtype("u4" if (bits + c_bits + 4) <= 32 else "u8")


def _get_module(cp: Any, bx: int, dx_bytes: int, by: int, dy_bytes: int) -> Any:
    key = (bx, dx_bytes, by, dy_bytes)
    mod = _MODULE_CACHE.get(key)
    if mod is None:
        opts = (
            "--fmad=false",
            "-DAX=" + ("V" if dx_bytes == 4 else "U"),
            "-DAY=" + ("V" if dy_bytes == 4 else "U"),
            f"-DBX={bx}",
            f"-DBY={by}",
        )
        mod = cp.RawModule(code=_cuda_source(), options=opts)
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
        z = max(k + 1, int(np.searchsorted(indptr, int(indptr[k]) + window, side="right") - 1))
        yield k, z
        k = z


class CudaPackedTape:
    """Bit-packed CSR+CSC GPU representation of a canonical integer-count matrix."""

    def __init__(self, cp: Any, lib: Any, X: sp.csr_matrix, max_count: int) -> None:
        from ._aj2_core import _csr_ptrs, _ptr

        self.cp = cp
        self.lib = lib
        self.X = X
        n, p = X.shape
        self.n = int(n)
        self.p = int(p)
        self.r = X.indptr  # int64 C-contiguous
        self.nz = int(self.r[-1])
        self.limit = int(max_count)
        self._closed = False

        # Compute exact row/column count statistics via native C++20 col_stats
        self.N = np.empty(n, dtype=np.float64)
        self.M = np.empty(p, dtype=np.float64)
        self.M2 = np.empty(p, dtype=np.float64)
        lib.intaglio_aj2_col_stats(n, p, *_csr_ptrs(X), *_ptr(self.M, self.M2, self.N))

        bx, dx = _word_layout(p, self.limit)
        by, dy = _word_layout(n, self.limit)
        self.bx, self.dx, self.by, self.dy = bx, dx, by, dy
        self.mod = _get_module(cp, bx, dx.itemsize, by, dy.itemsize)
        self.fn = self.mod.get_function

        # Encode row-major tape A in slabs so host->device staging stays tiny (~64 MB)
        self.dev_r = _upload(cp, self.r)
        self.A = cp.empty(self.nz, dtype=dx)
        df = cp.zeros(p, dtype=np.int32)
        bad = cp.zeros(1, dtype=np.uint64)
        ratio = np.divide(np.diff(self.r), self.N, out=np.zeros(n, dtype=np.float64), where=self.N > 0.0)
        self.depth = _upload(cp, ratio)

        for i0, i1 in _row_segments(self.r, 1 << 23):
            sl = slice(int(self.r[i0]), int(self.r[i1]))
            m = i1 - i0
            _run_warp(
                self.fn("encode"), m,
                np.int32(p), np.int64(self.r[i0]), self.dev_r[i0:],
                _upload(cp, X.indices[sl]), _upload(cp, X.data[sl]),
                self.A, df, bad,
            )
        if int(bad[0].item()) != 0:
            self.close()
            raise ValueError("Invalid entry encountered while encoding GPU tape.")

        # Build column indptr and bit-packed transpose B on GPU via bitmap slabs
        self.dev_c = cp.empty(p + 1, dtype=np.int64)
        self.dev_c[0] = 0
        cp.cumsum(df, dtype=np.int64, out=self.dev_c[1:])
        del df, bad
        self.ptr = self.dev_c.get()
        self.B = cp.empty(self.nz, dtype=dy)
        self._transpose_slabs(words=1 << 23)

        self.ax = cp.ones(n, dtype=np.float32)
        self.bx_w = cp.ones(p, dtype=np.float32)

    def _transpose_slabs(self, words: int = 1 << 23) -> None:
        cp = self.cp
        n, p = self.n, self.p
        mp = self.dev_c[:-1].copy()
        blocks = min((n + 31) // 32, max(1, words // max(p, 1)))
        maps = cp.empty(blocks * p, dtype=np.uint32)
        pos = cp.empty(blocks * p, dtype=np.int64)
        for a in range(0, n, 32 * blocks):
            w = min(n - a, 32 * blocks)
            g = (w + 31) // 32
            maps[: g * p].fill(0)
            _run_warp(self.fn("mark"), w, np.int32(p), self.dev_r[a:], self.A, maps)
            self.fn("prefix")(((p + 127) // 128,), (128,), (np.int32(g), np.int32(p), maps, pos, mp))
            _run_warp(self.fn("populate"), w, np.int32(p), np.int32(a), self.dev_r[a:], self.A, maps, pos, self.B)
        del maps, pos, mp

    def set_weights(self, a: np.ndarray, b: np.ndarray) -> None:
        self.ax = _upload(self.cp, np.ascontiguousarray(a, dtype=np.float32))
        self.bx_w = _upload(self.cp, np.ascontiguousarray(b, dtype=np.float32))

    def content_hashes(self, rank: np.ndarray) -> np.ndarray:
        out = self.cp.empty(self.n, dtype=np.uint64)
        _run_warp(self.fn("key"), self.n, self.dev_r, self.A, self.depth, _upload(self.cp, np.ascontiguousarray(rank, dtype=np.int32)), out)
        return out.get()

    def stamp_signs(self, hashes: np.ndarray, blocks_4: List[np.ndarray], seeds_4: List[int]) -> None:
        kh = _upload(self.cp, np.ascontiguousarray(hashes, dtype=np.uint64))
        gg = _upload(self.cp, np.ascontiguousarray(np.column_stack(blocks_4), dtype=np.int32))
        ss = _upload(self.cp, np.asarray(seeds_4, dtype=np.uint64))
        _run_warp(self.fn("stamp"), self.n, self.dev_r, self.A, kh, gg, ss)
        _run_warp(self.fn("restamp"), self.p, self.dev_c, self.B, kh, gg, ss)

    def extract_rows(self, rev: bool, sel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cp = self.cp
        c_ptr, tape, host_ptr = (self.dev_c, self.B, self.ptr) if rev else (self.dev_r, self.A, self.r)
        v = np.ascontiguousarray(sel, dtype=np.int32)
        d = host_ptr[v + 1] - host_ptr[v]
        r_out = np.empty(v.size + 1, dtype=np.int64)
        r_out[0] = 0
        if v.size:
            np.cumsum(d, dtype=np.int64, out=r_out[1:])
        k = int(r_out[-1])
        j_dev = cp.empty(k, dtype=np.int32)
        x_dev = cp.empty(k, dtype=np.float32)
        if v.size:
            self.fn("extract_B" if rev else "extract_A")(
                (int(v.size),), (128,),
                (np.int32(v.size), c_ptr, tape, self.depth, self.ax, self.bx_w, _upload(cp, v), _upload(cp, r_out), j_dev, x_dev),
            )
        return r_out, j_dev.get(), x_dev.get()

    def spmm_step(self, rev: bool, k: int, x_dev: Any, y_dev: Any) -> None:
        m, r_ptr, tape, pref = (self.p, self.dev_c, self.B, "right") if rev else (self.n, self.dev_r, self.A, "left")
        _run_warp(self.fn(f"{pref}{k}"), m, r_ptr, tape, self.depth, self.ax, self.bx_w, x_dev, y_dev)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for attr in ("dev_r", "dev_c", "A", "B", "depth", "ax", "bx_w"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        try:
            self.cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


class CudaMatrixView:
    """Thin CSR/CSC view backed by a resident ``CudaPackedTape`` (zero host Y/C materialization)."""

    def __init__(self, tape: CudaPackedTape, rev: bool) -> None:
        self.tape = tape
        self.rev = rev
        self.tag = "_B" if rev else "_A"
        self.shape = (tape.p, tape.n) if rev else (tape.n, tape.p)
        self.nnz = tape.nz
        self.indptr = tape.ptr if rev else tape.r
        self._cache: Optional[np.ndarray] = None

    def _args(self) -> Tuple[Any, ...]:
        t = self.tape
        return (t.dev_c, t.B, t.depth, t.ax, t.bx_w) if self.rev else (t.dev_r, t.A, t.depth, t.ax, t.bx_w)

    def set_weights(self, a: np.ndarray, b: np.ndarray) -> None:
        if not self.rev:
            self.tape.set_weights(a, b)
        self._cache = None

    def measures(self, pairs: bool = False) -> np.ndarray:
        if self._cache is None or (pairs and self._cache.shape[0] < 3):
            cp = self.tape.cp
            n = self.shape[0]
            out = cp.empty((2 + int(pairs), n), dtype=np.float64)
            _run_scalar(
                self.tape.fn("moments" + self.tag), n,
                *self._args(), out[0], out[1], out[2] if pairs else np.uint64(0),
            )
            self._cache = out.get()
        return self._cache

    def m24(self) -> Tuple[np.ndarray, np.ndarray]:
        c = self.measures(pairs=False)
        return c[0], c[1]

    def rowsums(self, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cp = self.tape.cp
        n = self.shape[0]
        out = cp.empty((2, n), dtype=np.float64)
        _run_warp(self.tape.fn("sums" + self.tag), n, *self._args(), _upload(cp, np.ascontiguousarray(w, dtype=np.float64)), out[0], out[1])
        z = out.get()
        return z[0], z[1]

    def mm_f64(self, X: np.ndarray) -> np.ndarray:
        n, p = self.shape
        k = int(X.shape[1])
        if k == 0:
            return np.empty((n, 0), dtype=np.float64)
        cp = self.tape.cp
        out = cp.empty((n, k), dtype=np.float64)
        self.tape.fn("scaled" + self.tag)(
            ((n + 7) // 8, (k + 15) // 16), (16, 8),
            (np.int32(n), *self._args(), np.int32(k), _upload(cp, np.ascontiguousarray(X, dtype=np.float64)), out),
        )
        return out.get()

    def __matmul__(self, K: sp.csr_matrix) -> sp.csr_matrix:
        n, p = self.shape
        d = int(K.shape[1])
        cp = self.tape.cp
        out = cp.zeros((n, d), dtype=np.float64)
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
        ix = np.flatnonzero((y < 0.0) | ((g > 0.0) & (u * (2.0 * y + 8.0 * g * g) >= math.sqrt(eps) * (1.0 - u) * y)))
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

    def _run(self, X: np.ndarray, k: int, share_dev: Any = None) -> np.ndarray:
        h = self._h.ravel()[: self.p * k].reshape(self.p, k)
        y = self._y.ravel()[: self.n * k].reshape(self.n, k)
        self.tape.spmm_step(True, k, _upload(self.cp, np.ascontiguousarray(X, dtype=np.float64)), h)
        if share_dev is not None:
            h *= share_dev[:, None]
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


def translated_gpu_slabs(
    lib: Any, n: int, parts: np.ndarray, kw: int, ptr_ord: np.ndarray, idx_ord: np.ndarray,
    C_view: CudaMatrixView, a_r: np.ndarray, B_qy: np.ndarray, g_r: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream translated column slabs from GPU tape into native ``intaglio_aj2_translated``."""
    from ._aj2_core import _ptr

    q = int(B_qy.shape[1])
    vol = np.r_[0, np.cumsum(np.diff(C_view.indptr)[idx_ord], dtype=np.int64)][ptr_ord]
    count = np.zeros(6, dtype=np.int64)
    answer = np.zeros(5, dtype=np.float64)
    best = -math.inf
    chunk = max(512, kw)
    for ca, cb in zip(parts[:-1].tolist(), parts[1:].tolist()):
        length = cb - ca
        if length <= kw // 2:
            continue
        h = min(kw, length)
        stop = cb - h + 1
        a = ca
        while a < stop:
            b = int(np.searchsorted(vol, vol[a] + (1 << 23), side="right")) - h
            b = min(stop, a + max(1, (b - a) // chunk) * chunk)
            first = (ptr_ord[a : b + h] - ptr_ord[a]).astype(np.int32, copy=False)
            ids = idx_ord[ptr_ord[a] : ptr_ord[b + h - 1]]
            ord1 = np.arange(ids.size, dtype=np.int32)
            chrom_s = np.array([0, b - a + h - 1], dtype=np.int32)
            work = np.zeros(6, dtype=np.int64)
            r_out = np.zeros(5, dtype=np.float64)
            rp_s, ri_s, rx_s = C_view.tape.extract_rows(True, ids)
            v_s = np.ascontiguousarray(a_r[ids], dtype=np.float64)
            B_s = np.ascontiguousarray(B_qy[ids], dtype=np.float64)
            g_s = np.ascontiguousarray(g_r[ids], dtype=np.float64)
            err = int(lib.intaglio_aj2_translated(
                n, q, 1, kw, *_ptr(chrom_s, first, ord1, rp_s, ri_s, rx_s, v_s, B_s, g_s, work, r_out),
            ))
            if err != 0:
                raise RuntimeError(f"intaglio_aj2_translated failed with code {err}.")
            if work[1] > 0 and r_out[0] > best:
                best = float(r_out[0])
                answer[:] = r_out
                count[4:] = a + work[4:]
            count[:4] += work[:4]
            a = b
    return count, answer


def lead4_signed_gpu(
    tape: CudaPackedTape,
    prior: Any,
    hashes: np.ndarray,
    blocks_4: List[np.ndarray],
    nonces_4: List[int],
    row_mass: np.ndarray,
    Q0: np.ndarray,
    lev0: np.ndarray,
    share_c: np.ndarray,
    seeds_4: List[int],
    width: float,
    steps: int,
) -> List[float]:
    """Run all 4 signed-horizon random-phase Lanczos draws simultaneously on GPU via left4/right4."""
    from ._aj2_core import _orth_dgs, _subtract_Q

    n = tape.n
    cp = tape.cp
    tape.stamp_signs(hashes, blocks_4, nonces_4)
    share_dev = _upload(cp, share_c)
    coll = CudaCollision(tape)

    def _prod4(V4: np.ndarray) -> np.ndarray:
        return coll._run(V4, 4, share_dev=share_dev)

    # Diagonal correction D_s for all 4 signed draws simultaneously
    q_dim = int(Q0.shape[1])
    R0_all = np.empty((n, q_dim, 4), dtype=np.float64)
    for qi in range(q_dim):
        R0_all[:, qi, :] = _prod4(np.broadcast_to(Q0[:, qi : qi + 1], (n, 4)))
    D_s = np.empty((n, 4), dtype=np.float64)
    denom_mask = lev0 < (1.0 - np.finfo(np.float64).eps)
    for d_i in range(4):
        R0 = R0_all[:, :, d_i]
        v0 = row_mass + np.einsum("ij,ij->i", Q0, Q0 @ (Q0.T @ R0) - 2.0 * R0)
        D_s[:, d_i] = np.divide(v0, 1.0 - lev0, out=np.zeros_like(v0), where=denom_mask)

    def _apply4(U4: np.ndarray) -> np.ndarray:
        Rm = _subtract_Q(prior.Q, U4)
        Vm = _subtract_Q(Q0, prior.T[:, None] * Rm)
        Gm = _prod4(Vm)
        Hm = _subtract_Q(Q0, Gm - D_s * Vm)
        out = _subtract_Q(prior.Q, prior.T[:, None] * Hm)
        if prior.amplitude > 0.0:
            out = out + prior.b[:, None] * (prior.amplitude * (prior.b @ U4))
        return out

    if n <= 256:
        vals = np.empty((4, n, n), dtype=np.float64)
        for i in range(n):
            v = np.zeros((n, 4), dtype=np.float64)
            v[i] = 1.0
            vals[:, :, i] = _apply4(v).T
        ev = np.linalg.eigvalsh(0.5 * (vals + vals.transpose(0, 2, 1)))[:, -1]
        return [float(x) for x in ev]

    X = np.column_stack([_subtract_Q(prior.Q, np.random.default_rng(s).standard_normal(n)) for s in seeds_4])
    X /= np.maximum(la.norm(X, axis=0), 1e-30)
    m = min(n, max(steps, 24))
    U_list = [np.empty((n, m), order="F", dtype=np.float64) for _ in range(4)]
    done = np.zeros(4, dtype=bool)
    a_l: List[List[float]] = [[] for _ in range(4)]
    b_l: List[List[float]] = [[] for _ in range(4)]
    best = np.full(4, -math.inf, dtype=np.float64)
    cnt = np.zeros(4, dtype=np.int32)
    for j in range(n):
        R = _apply4(X)
        for i in np.flatnonzero(~done):
            if j == U_list[i].shape[1]:
                new_u = np.empty((n, min(n, 2 * j)), order="F", dtype=np.float64)
                new_u[:, :j] = U_list[i]
                U_list[i] = new_u
            U_list[i][:, j] = X[:, i]
            u = R[:, i].copy()
            alpha, beta = _orth_dgs(U_list[i][:, : j + 1], u)
            a_l[i].append(alpha)
            over = (j + 1 == n) or (beta <= np.finfo(np.float64).eps * max(1.0, abs(alpha)))
            if over or j + 1 >= m:
                ev, vec = la.eigh_tridiagonal(a_l[i], b_l[i], select="i", select_range=(j, j))
                top = float(ev[0])
                err = abs(beta * float(vec[-1, 0]))
                tol = max(width / math.sqrt(n), float(np.finfo(np.float32).eps) * abs(top))
                cnt[i] = (cnt[i] + 1) if (err <= tol and abs(best[i] - top) <= tol) else 0
                best[i] = top
                if over or cnt[i] >= 2:
                    done[i] = True
                    X[:, i] = 0.0
                    continue
            b_l[i].append(beta)
            X[:, i] = u / beta
        if bool(done.all()):
            break
    return [float(x) for x in best]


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

    d_sum = cp.empty(p, dtype=np.float64)
    d_sq = cp.empty(p, dtype=np.float64)
    d_nnz = cp.empty(p, dtype=np.int64)
    d_W = cp.empty((p, D), dtype=np.float64)
    d_batch = cp.zeros((n_b, p), dtype=np.float64) if n_b > 1 else cp.empty(0, dtype=np.float64)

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
