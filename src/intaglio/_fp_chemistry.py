"""Finite 21-bp strand-symmetric Tn5 cleavage chemistry field.

Learns a palindromic all-separation (d = 1..20) conditional logistic cleavage
field from adjacent cut comparisons on deduplicated fragments, with exact
sandwich effective-sample-size weighting and cross-chromosome RKHS contrast
shrinkage. All predictions exclude the scored chromosome when >= 2 chromosomes
are present.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import fmin_l_bfgs_b

_ONE = 22 * 4
_RKHS_DIM = 21 * 4 + 210 * 16


class _WalshFrame:
    """Orthogonal palindromic Walsh-difference subspace for separation order 1 or 20."""

    def __init__(self, order: int) -> None:
        if order not in (1, 20):
            raise ValueError(f"Unsupported order {order}")
        self.order = order
        self.d = 31 + (90 if order == 1 else 960)
        lens = 22 - np.arange(1, order + 1)
        self.beg = np.cumsum(np.r_[0, lens[:-1]])
        self.n = int(lens.sum())
        self.label = np.repeat(np.arange(order), lens)
        self.rev = np.concatenate([np.arange(a, a + b)[::-1] for a, b in zip(self.beg, lens)])
        self.lens = lens[:, None, None]
        self.start = self.beg + self.lens[:, 0, 0] - 1
        self.size = _ONE + self.n * 16
        self.adj = _ONE + 16 * 21

    def project(self, x: np.ndarray) -> np.ndarray:
        y = x[:_ONE].reshape(22, 4)
        z = x[_ONE:].reshape(self.n, 4, 4)
        y = y - y.mean(1, keepdims=True)
        y = 0.5 * (y - y[::-1, ::-1])
        y = y - y.mean(0)
        z = z - z.mean(1, keepdims=True) - z.mean(2, keepdims=True) + z.mean((1, 2), keepdims=True)
        z = 0.5 * (z - z[self.rev, ::-1, ::-1].swapaxes(1, 2))
        z = z - (np.add.reduceat(z, self.beg) / self.lens)[self.label]
        return np.concatenate([y.ravel(), z.ravel()])

    def edge(self, x: np.ndarray) -> np.ndarray:
        y = 2.0 * x[:_ONE].reshape(22, 4)
        z = 4.0 * x[_ONE:].reshape(-1, 4, 4)
        z[:21] += y[:21, :, None]
        z[20] += y[21, None, :]
        return np.ascontiguousarray(z, dtype=np.float64)

    def field(self, x: np.ndarray) -> np.ndarray:
        y = np.cumsum(x[:_ONE].reshape(22, 4), axis=0)[:-1] * 2.0
        z = x[_ONE:].reshape(-1, 4, 4) * 4.0
        t = np.cumsum(z, axis=0)
        p = np.zeros_like(t)
        p[1:] = t[:-1]
        t = t - p[self.beg][self.label]
        a = np.delete(t, self.start, axis=0)
        y[1:-1] *= 0.5
        a[:20] += y[:-1, :, None]
        a[:20] += y[1:, None, :]
        return np.ascontiguousarray(a, dtype=np.float64)

    def grad(self, z: np.ndarray) -> np.ndarray:
        p = np.concatenate([z[:21].sum(2), z[20:21].sum(1)])
        return self.project(np.concatenate([2.0 * p.ravel(), 4.0 * z.ravel()]))

    def fit(self, lib, codes: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, float]:
        n = float(weights.sum())
        if n <= 0.0 or codes.shape[0] == 0:
            return np.zeros(self.size, dtype=np.float64), 0.0
        d = float(self.d)

        def cost(x: np.ndarray) -> Tuple[float, np.ndarray]:
            z = self.edge(self.project(x))
            g = np.zeros_like(z)
            obj = np.zeros(1, dtype=np.float64)
            if self.order == 20:
                lib.intaglio_fp_pack_fit(
                    codes.ctypes.data, weights.ctypes.data, int(codes.shape[0]),
                    z.ctypes.data, g.ctypes.data, obj.ctypes.data,
                )
            else:
                lib.intaglio_fp_sign_weighted_order1(
                    codes.ctypes.data, weights.ctypes.data, int(codes.shape[0]),
                    z.ctypes.data, g.ctypes.data, obj.ctypes.data,
                )
            grad = self.grad(g)
            return float((4.0 * obj[0] + 0.5 * d * float(x @ x)) / (n + d)), (4.0 * grad + d * x) / (n + d)

        eps = np.finfo(float).eps
        tol = float(eps ** 0.5 / (self.d ** 0.5))
        limit = int(np.iinfo(np.int32).max)
        x, _, _ = fmin_l_bfgs_b(cost, np.zeros(self.size, dtype=np.float64), factr=1.0, pgtol=tol, maxfun=limit, maxiter=limit)
        x = self.project(x)
        return np.ascontiguousarray(x, dtype=np.float64), n


_FRAMES = {1: _WalshFrame(1), 20: _WalshFrame(20)}


def _extract_edges(lib, seq_u8: np.ndarray, cuts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if cuts.size == 0:
        return np.zeros((0, 21), dtype=np.uint8), np.zeros((0, 2), dtype=np.int32)
    pos, cnt = np.unique(cuts, return_counts=True)
    pos = np.ascontiguousarray(pos, dtype=np.int32)
    cnt = np.ascontiguousarray(cnt, dtype=np.int32)
    n = int(pos.size)
    pairs = np.empty((2 * n, 2), dtype=np.int32)
    codes = np.empty((2 * n, 21), dtype=np.uint8)
    audit = np.zeros(3, dtype=np.int64)
    m = int(
        lib.intaglio_fp_edges(
            seq_u8.ctypes.data, int(seq_u8.size),
            pos.ctypes.data, cnt.ctypes.data, n,
            pairs.ctypes.data, codes.ctypes.data, audit.ctypes.data,
        )
    )
    return np.ascontiguousarray(codes[:m]), np.ascontiguousarray(pairs[:m])


def _collapse_endpoints(left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if left.size == 0:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int64),
        )
    order = np.lexsort((right, left))
    x = left[order]
    y = right[order]
    first = np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1])]
    weight = np.diff(np.r_[np.flatnonzero(first), len(x)]).astype(np.int64)
    return (
        np.ascontiguousarray(x[first], dtype=np.int32),
        np.ascontiguousarray(y[first], dtype=np.int32),
        weight,
    )


def _sandwich_design(mult: np.ndarray, pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if mult.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    g = int(np.gcd.reduce(mult))
    h = (mult // g).astype(np.float64)
    denom = float(h @ h)
    d = float(h.sum()) / denom if denom > 0.0 else 1.0
    mass = np.ascontiguousarray(h * d, dtype=np.float64)
    w_pairs = np.ascontiguousarray((pairs // g).astype(np.float64) * d, dtype=np.float64)
    return mass, w_pairs


def fit_chrom_chemistry(
    lib, seq_u8: np.ndarray, left: np.ndarray, right: np.ndarray
) -> Optional[Tuple[Dict[int, Tuple[float, np.ndarray]], Tuple[np.ndarray, np.ndarray]]]:
    """Fit per-chromosome order-1 and order-20 sandwich fields and RKHS contrast moments."""
    if left.size == 0:
        return None
    seq_c = np.ascontiguousarray(seq_u8, dtype=np.uint8)
    l_c = np.ascontiguousarray(left, dtype=np.int32)
    r_c = np.ascontiguousarray(right, dtype=np.int32)
    codes, pairs = _extract_edges(lib, seq_c, np.concatenate([l_c, r_c]))
    if codes.shape[0] == 0:
        return None
    u_l, u_r, mult = _collapse_endpoints(l_c, r_c)
    mass, w_pairs = _sandwich_design(mult, pairs)
    theta_by_order: Dict[int, Tuple[float, np.ndarray]] = {}
    for order in (1, 20):
        theta, n_eff = _FRAMES[order].fit(lib, codes, w_pairs)
        theta_by_order[order] = (n_eff, theta)
    near_field = _FRAMES[1].field(theta_by_order[1][1])
    zero_field = np.zeros_like(near_field)
    coeff = np.zeros((_RKHS_DIM, 3), dtype=np.float64)
    scatter = np.zeros((2, 3), dtype=np.float64)
    audit = np.zeros(5, dtype=np.int64)
    lib.intaglio_fp_clustered(
        seq_c.ctypes.data, int(seq_c.size),
        u_l.ctypes.data, u_r.ctypes.data, int(u_l.size),
        mass.ctypes.data, zero_field.ctypes.data, near_field.ctypes.data,
        coeff.ctypes.data, scatter.ctypes.data, audit.ctypes.data,
    )
    return theta_by_order, (coeff, scatter)


def _pad_field(x: np.ndarray) -> np.ndarray:
    arr = x.reshape(-1, 4, 4)
    if arr.shape[0] == 210:
        return arr
    return np.concatenate([arr, np.zeros((210 - arr.shape[0], 4, 4), dtype=np.float64)], axis=0)


def _rkhs_shrinkage(diags: Sequence[Tuple[np.ndarray, np.ndarray]]) -> float:
    if not diags:
        return 0.0
    q = sum(d[0] for d in diags)
    sc = sum(d[1] for d in diags)
    x = q[:84].reshape(21, 4, 3)
    z = q[84:].reshape(-1, 4, 4, 3)
    x = x - x.mean(1, keepdims=True)
    x = x + x[::-1, ::-1]
    y = z - z.mean(1, keepdims=True) - z.mean(2, keepdims=True) + z.mean((1, 2), keepdims=True)
    splits = np.cumsum(np.arange(20, 1, -1))
    rev = np.concatenate([t[::-1, ::-1, ::-1].swapaxes(1, 2) for t in np.split(y, splits)])
    y = 2.0 * (y + rev)
    vec = np.concatenate([x.reshape(-1, 3), y.reshape(-1, 3)], axis=0)
    tail_pow = float(np.sum(vec[84 + 320 :, 2] ** 2))
    tail_var = float(sc[1, 2])
    if tail_pow <= 0.0:
        return 0.0
    return max(0.0, (tail_pow - tail_var) / tail_pow)


def _combine_subset(
    parts: Sequence[Tuple[Dict[int, Tuple[float, np.ndarray]], Tuple[np.ndarray, np.ndarray]]]
) -> Tuple[float, np.ndarray]:
    if not parts:
        return 0.0, np.zeros((210, 4, 4), dtype=np.float64)
    fields_by_order: Dict[int, np.ndarray] = {}
    dose_total = 0.0
    for order in (1, 20):
        frame = _FRAMES[order]
        s = np.zeros(frame.size, dtype=np.float64)
        n_sum = 0.0
        for theta_map, _ in parts:
            w, th = theta_map[order]
            if w > 0.0:
                s += w * th
                n_sum += w
        avg = s / n_sum if n_sum > 0.0 else s
        fields_by_order[order] = _pad_field(frame.field(avg))
        dose_total = n_sum
    h_tail = _rkhs_shrinkage([p[1] for p in parts])
    near = fields_by_order[1]
    full = fields_by_order[20]
    field = np.ascontiguousarray(near + h_tail * (full - near), dtype=np.float64)
    return dose_total, field


def combine_loco_fields(
    chrom_parts: Dict[str, Tuple[Dict[int, Tuple[float, np.ndarray]], Tuple[np.ndarray, np.ndarray]]]
) -> Dict[Optional[str], Tuple[float, np.ndarray]]:
    """Build leave-one-chromosome-out (and pooled fallback) 21-bp finite Tn5 fields."""
    if not chrom_parts:
        return {}
    names = sorted(chrom_parts.keys())
    out: Dict[Optional[str], Tuple[float, np.ndarray]] = {}
    out[None] = _combine_subset([chrom_parts[c] for c in names])
    if len(names) == 1:
        out[names[0]] = out[None]
        return out
    for c in names:
        others = [chrom_parts[k] for k in names if k != c]
        out[c] = _combine_subset(others)
    return out


def pack_field_table(lib, field: np.ndarray) -> np.ndarray:
    f_c = np.ascontiguousarray(field, dtype=np.float64)
    packed = np.empty((21, 64, 64), dtype=np.float64)
    lib.intaglio_fp_pack_field(f_c.ctypes.data, packed.ctypes.data)
    return packed


def predict_site_bias(
    lib, seq_bytes: bytes, centers: np.ndarray, radius: int, dose: float, packed_table: np.ndarray
) -> np.ndarray:
    s_u8 = np.frombuffer(seq_bytes, dtype=np.uint8)
    c_i32 = np.ascontiguousarray(centers, dtype=np.int32)
    out = np.empty((int(c_i32.size), 2 * radius + 1), dtype=np.float32)
    if c_i32.size == 0:
        return out
    lib.intaglio_fp_table_predict(
        s_u8.ctypes.data, int(s_u8.size),
        c_i32.ctypes.data, int(c_i32.size), int(radius),
        float(dose), packed_table.ctypes.data, out.ctypes.data,
    )
    return out
