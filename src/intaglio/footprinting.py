"""Base-pair LOCO Tn5-deconvolved TF footprinting, differential footprinting, and chunked motif deviations."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm, t as student_t

from ._fp_chemistry import pack_field_table, predict_site_bias
from ._fp_scoring import score_motif_shift_reference
from ._native import _single_thread_blas, get_native_lib
from .elements import call_accessible_elements
from .fragments import ChromatinDataset, read_chrom_sequence, read_chrom_shard
from .io import MotifPWM, compute_exact_pwm_threshold, recalibrate_motifs_for_gc
from .openness import lies_within
from .store import CompactChromatinStore
from .tn5_bias import Tn5BiasModel


_BASE_LUT = np.full(256, -1, dtype=np.int8)
for _c, _v in [(b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)]:
    _BASE_LUT[_c[0]] = _v


def _make_column_shuffled_decoy(
    motif: MotifPWM,
    rng: np.random.Generator,
    bg_probs: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> MotifPWM:
    """Create a GC- and IC-matched column-shuffled/complemented decoy PWM for z-score calibration."""
    W = motif.prob.shape[0]
    perm = rng.permutation(W)
    P_dec = motif.prob[perm].copy()
    flip = rng.random(W) < 0.5
    P_dec[flip] = P_dec[flip][:, [3, 2, 1, 0]]
    bg_arr = np.asarray(bg_probs, dtype=np.float64)[None, :]
    lo = np.log2(np.maximum(P_dec.astype(np.float64), 1e-9) / bg_arr)
    ic = np.maximum(0.0, 2.0 + np.sum(P_dec * np.log2(np.maximum(P_dec, 1e-9)), axis=1))
    max_s = float(lo.max(axis=1).sum())
    thr = compute_exact_pwm_threshold(lo, bg_probs=bg_probs, pvalue=1e-4)
    return MotifPWM(
        motif_id=f"DECOY_{motif.motif_id}",
        tf_name=f"DECOY_{motif.tf_name}",
        prob=P_dec.astype(np.float32),
        log_odds=lo.astype(np.float32),
        ic=ic.astype(np.float32),
        max_score=max_s,
        threshold=thr,
    )


def _steric_kernel_for_motif(motif: MotifPWM, R_nfr: int, sigma_tn5: float = 4.5) -> np.ndarray:
    """Physical steric occlusion kernel K_steric = IC * G_{4.5bp} (Tn5 homodimer half-width = 4.5 bp)."""
    win_len = 2 * R_nfr + 1
    ic_pad = np.zeros(win_len, dtype=np.float64)
    w = motif.ic.size
    start = R_nfr - w // 2
    end = start + w
    s0 = max(0, start)
    e0 = min(win_len, end)
    ic_pad[s0:e0] = motif.ic[s0 - start : e0 - start]
    if ic_pad.max() > 0:
        ic_pad /= ic_pad.max()

    rad = int(np.ceil(3.5 * sigma_tn5))
    gx = np.arange(-rad, rad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (gx / sigma_tn5) ** 2)
    g /= g.sum()
    k = np.convolve(ic_pad, g, mode="full")[rad : rad + win_len]
    if k.max() > 0:
        k /= k.max()
    return k.astype(np.float32)


def _merge_spans(region_starts: np.ndarray, region_ends: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(region_starts, kind="stable")
    rs = region_starts[order]
    re_ = region_ends[order]
    merged_s = [int(max(0, rs[0]))]
    merged_e = [int(min(seq_len, re_[0]))]
    for s, e in zip(rs[1:], re_[1:]):
        s_i = int(max(0, s))
        e_i = int(min(seq_len, e))
        if s_i <= merged_e[-1]:
            if e_i > merged_e[-1]:
                merged_e[-1] = e_i
        else:
            merged_s.append(s_i)
            merged_e.append(e_i)
    return np.array(merged_s, dtype=np.int64), np.array(merged_e, dtype=np.int64)


def scan_motifs_in_regions(
    seq_bytes: bytes,
    region_starts: np.ndarray,
    region_ends: np.ndarray,
    motifs: Sequence[MotifPWM],
    max_sites_per_motif_chrom: Optional[int] = None,
) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fast vectorized PWM scan over genomic regions (both strands) with capless dynamic sizing by default."""
    seq_arr = _BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)]
    seq_len = seq_arr.size
    if region_starts.size == 0 or len(motifs) == 0:
        return {}

    merged_s, merged_e = _merge_spans(region_starts, region_ends, seq_len)
    if merged_s.size == 0:
        return {}
    if int(merged_e[-1]) > np.iinfo(np.int32).max:
        agg: Dict[int, Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {}
        win_bp = 1_500_000_000
        pad_m = max((int(mt.prob.shape[0]) for mt in motifs), default=32) + 8
        w0 = int(merged_s[0])
        while w0 < int(merged_e[-1]):
            w1 = min(seq_len, w0 + win_bp)
            p0 = max(0, w0 - pad_m)
            p1 = min(seq_len, w1 + pad_m)
            m = (merged_e > p0) & (merged_s < p1)
            if np.any(m):
                sub_s = np.maximum(merged_s[m], p0) - p0
                sub_e = np.minimum(merged_e[m], p1) - p0
                sub_hits = scan_motifs_in_regions(
                    seq_bytes[p0:p1], sub_s, sub_e, motifs, max_sites_per_motif_chrom=max_sites_per_motif_chrom
                )
                for midx, (c_loc, sc_loc, st_loc) in sub_hits.items():
                    c_glob = c_loc.astype(np.int64) + p0
                    keep_w = (c_glob >= w0) & (c_glob < w1)
                    if np.any(keep_w):
                        entry = agg.setdefault(midx, ([], [], []))
                        entry[0].append(c_glob[keep_w])
                        entry[1].append(sc_loc[keep_w])
                        entry[2].append(st_loc[keep_w])
            w0 = w1
        return {
            midx: (np.concatenate(cs), np.concatenate(scs), np.concatenate(sts))
            for midx, (cs, scs, sts) in agg.items()
        }
    total_len = int(np.sum(merged_e - merged_s + 32))
    cat_seq = np.full(total_len, -1, dtype=np.int8)
    cat_pos = np.full(total_len, -1, dtype=np.int32)
    cur = 0
    for s, e in zip(merged_s, merged_e):
        L = int(e - s)
        if L <= 0:
            continue
        cat_seq[cur : cur + L] = seq_arr[s:e]
        cat_pos[cur : cur + L] = np.arange(s, e, dtype=np.int32)
        cur += L + 32

    cat_seq = cat_seq[:cur]
    cat_pos = cat_pos[:cur]
    if cat_seq.size < 8:
        return {}

    # When max_sites_per_motif_chrom is None, allocate exact theoretical maximum non-overlapping hits (no silent cap!)
    lib = get_native_lib()
    results: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if lib is not None:
        cat_seq_c = np.ascontiguousarray(cat_seq, dtype=np.int8)
        cat_pos_c = np.ascontiguousarray(cat_pos, dtype=np.int32)
        buf_cap = int(max_sites_per_motif_chrom) if max_sites_per_motif_chrom is not None else min(max(65536, int(cat_seq_c.size // 4)), 4_000_000)
        out_c = np.empty(buf_cap, dtype=np.int32)
        out_s = np.empty(buf_cap, dtype=np.float32)
        out_st = np.empty(buf_cap, dtype=np.int8)
        for m_idx, m in enumerate(motifs):
            W = m.log_odds.shape[0]
            if cat_seq_c.size < W:
                continue
            lo_f = np.ascontiguousarray(m.log_odds, dtype=np.float32)
            lo_r = np.ascontiguousarray(m.log_odds[::-1, ::-1], dtype=np.float32)
            n_hit = lib.intaglio_scan_pwm_one(
                cat_seq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                cat_pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(cat_seq_c.size),
                lo_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                lo_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int32(W),
                ctypes.c_float(m.threshold),
                ctypes.c_int32(buf_cap),
                out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_st.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            )
            if n_hit > 0:
                results[m_idx] = (out_c[:n_hit].copy(), out_s[:n_hit].copy(), out_st[:n_hit].copy())
        return results

    # Pure-NumPy fallback
    idx_safe = np.where(cat_seq >= 0, cat_seq, 4).astype(np.int32)
    for m_idx, m in enumerate(motifs):
        W = m.log_odds.shape[0]
        if cat_seq.size < W:
            continue
        lo_fwd = np.hstack([m.log_odds, np.full((W, 1), -1e4, dtype=np.float32)])
        lo_rev = np.hstack([m.log_odds[::-1, ::-1], np.full((W, 1), -1e4, dtype=np.float32)])
        n_pos = cat_seq.size - W + 1
        sc_fwd = np.zeros(n_pos, dtype=np.float32)
        sc_rev = np.zeros(n_pos, dtype=np.float32)
        for j in range(W):
            col = idx_safe[j : j + n_pos]
            sc_fwd += lo_fwd[j, col]
            sc_rev += lo_rev[j, col]
        best_sc = np.maximum(sc_fwd, sc_rev)
        hits = np.flatnonzero(best_sc >= m.threshold)
        if hits.size == 0:
            continue
        if hits.size > 1:
            keep = []
            best_h = hits[0]; best_v = best_sc[hits[0]]
            for h in hits[1:]:
                if h - best_h < W:
                    if best_sc[h] > best_v:
                        best_h = h; best_v = best_sc[h]
                else:
                    keep.append(best_h); best_h = h; best_v = best_sc[h]
            keep.append(best_h)
            hits = np.array(keep, dtype=np.int64)
        if max_sites_per_motif_chrom is not None and hits.size > max_sites_per_motif_chrom:
            top = np.argpartition(-best_sc[hits], max_sites_per_motif_chrom)[:max_sites_per_motif_chrom]
            hits = np.sort(hits[top])
        centers = cat_pos[hits] + (W // 2)
        scores = best_sc[hits]
        sf_h = sc_fwd[hits]; sr_h = sc_rev[hits]
        strands = np.where(sf_h > sr_h, 1, np.where(sr_h > sf_h, -1, 0)).astype(np.int8)
        valid_c = centers >= 0
        results[m_idx] = (centers[valid_c], scores[valid_c], strands[valid_c])

    return results


def _dataset_empirical_gc(dataset: ChromatinDataset) -> float:
    gc = dataset.leaf_gc.astype(np.float64)
    if gc.size == 0 or float(np.std(gc)) < 1e-4:
        return 0.5
    return float(np.clip(np.mean(gc), 0.1, 0.9))


def _motif_kl_nats(motif: MotifPWM) -> float:
    """Exact motif Kullback-Leibler information content ``D_KL(P || bg)`` in nats (``0 * ln 0 = 0``)."""
    P = np.maximum(np.asarray(motif.prob, dtype=np.float64), 0.0)
    row_sums = np.sort(P, axis=1).sum(axis=1, keepdims=True)
    P = np.divide(P, row_sums, out=np.full_like(P, 0.25), where=row_sums > 0.0)
    lo_nats = np.asarray(motif.log_odds, dtype=np.float64) * np.log(2.0)
    pos = P > 0.0
    if not np.any(pos):
        return 0.0
    terms = np.where(pos, P * np.maximum(lo_nats, -700.0), 0.0)
    row_kl = np.sum(np.sort(terms, axis=1), axis=1)
    kl = float(math.fsum(np.sort(row_kl).tolist()))
    return kl if kl > 1e-12 else 0.0


def _mean_field_focal_exceedance_logz(
    motif: MotifPWM,
    bg_probs: Tuple[float, float, float, float],
    nfr_max: int,
    granularity: float = 0.01,
) -> float:
    """1D-DP mean-field i.i.d.-base focal exceedance baseline ``E_bg[ln((e^s + 2*K0 - 1)/(2*K0)) | s >= threshold]``.

    Runs an exact 1D dynamic program over the focal motif window and approximates the remaining
    ``2*K0 - 1`` window placements by their unit mean-field expectation ``1``. Computed strictly from
    ``(motif, bg_probs, nfr_max)`` with zero dependence on closed-chromatin sites, so sequence repeats
    in closed chromatin cannot shift the sequence affinity baseline.
    """
    lo = np.asarray(motif.log_odds, dtype=np.float64)
    bg = np.asarray(bg_probs, dtype=np.float64)
    W = int(lo.shape[0])
    K0 = max(1, 2 * int(nfr_max) + 1)
    e_thr = float(motif.threshold) * np.log(2.0)
    fallback = float(np.logaddexp(e_thr, np.log(max(2.0 * K0 - 1.0, 1.0))) - np.log(2.0 * K0))
    if W <= 0:
        return fallback
    lo_safe = np.where(np.isfinite(lo), np.maximum(lo, -100.0), -100.0)
    q_lo = np.floor(lo_safe / granularity).astype(np.int64)
    sh = q_lo.min(axis=1)
    q_sh = q_lo - sh[:, None]
    tot_shift = int(sh.sum())
    max_s = int(q_sh.max(axis=1).sum())
    if max_s > 200_000:
        return fallback
    dp = np.zeros(max_s + 1, dtype=np.float64)
    dp[0] = 1.0
    for j in range(W):
        nxt = np.zeros_like(dp)
        for b in range(4):
            s_jb = int(q_sh[j, b])
            if bg[b] > 0.0:
                nxt[s_jb:] += dp[: len(dp) - s_jb] * bg[b]
        dp = nxt
    bits = (np.arange(len(dp), dtype=np.float64) + float(tot_shift)) * granularity
    mask = (bits >= float(motif.threshold) - granularity) & (dp > 0.0)
    if not np.any(mask):
        return fallback
    p_tail = dp[mask] / float(dp[mask].sum())
    nats_tail = bits[mask] * np.log(2.0)
    vals = np.logaddexp(nats_tail, np.log(max(2.0 * K0 - 1.0, 1.0))) - np.log(2.0 * K0)
    return float(np.sum(p_tail * vals))


def _nfr_partition_sites_numpy(
    chrom_lut: np.ndarray,
    centers: np.ndarray,
    lo_fwd_nats: np.ndarray,
    lo_rev_nats: np.ndarray,
    L_nfr: int,
) -> np.ndarray:
    """Pure-NumPy twin of ``intaglio_nfr_partition_sites`` (double-precision overflow-safe log-sum-exp)."""
    W = int(lo_fwd_nats.shape[0])
    clen = int(chrom_lut.size)
    n_sites = int(centers.size)
    out = np.zeros(n_sites, dtype=np.float64)
    if clen < W or W <= 0 or L_nfr < 0 or n_sites == 0:
        return out
    half_w = W // 2
    max_start = clen - W
    lo_f = np.asarray(lo_fwd_nats, dtype=np.float64)
    lo_r = np.asarray(lo_rev_nats, dtype=np.float64)
    pos_idx = np.arange(W, dtype=np.int64)
    for i in range(n_sites):
        c = int(centers[i])
        x0 = max(0, c - int(L_nfr) - half_w)
        x1 = min(max_start, c + int(L_nfr) - half_w)
        if x1 < x0:
            continue
        sub = chrom_lut[x0 : x1 + W]
        wins = np.lib.stride_tricks.sliding_window_view(sub, W)
        valid = np.all(wins >= 0, axis=1)
        k = int(np.sum(valid))
        if k == 0:
            continue
        wv = wins[valid]
        sf = np.sum(lo_f[pos_idx[None, :], wv], axis=1)
        sr = np.sum(lo_r[pos_idx[None, :], wv], axis=1)
        mx = float(max(np.max(sf), np.max(sr)))
        if not np.isfinite(mx):
            out[i] = float(np.log(1e-300) - np.log(2.0 * float(k)))
            continue
        acc = float(np.sum(np.exp(sf - mx) + np.exp(sr - mx)))
        out[i] = (mx + float(np.log(max(acc, 1e-300)))) - float(np.log(2.0 * float(k)))
    return out


def _compute_sbb_binding_posterior(
    z_fp: np.ndarray,
    z_vspan: np.ndarray,
    z_acc: np.ndarray,
    qvals: np.ndarray,
    is_closed_ctrl: np.ndarray,
    M_acc_all: np.ndarray,
    alpha: float = 0.05,
    min_cuts: float = 5.0,
    *,
    z_abs: Optional[np.ndarray] = None,
    s_chrom: Optional[np.ndarray] = None,
    s_chrom_bg: float = 0.0,
    seq_term: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute calibrated per-site TF binding posterior ``p_bind`` in ``[0, 1]`` and ``occ_score``
    via one unified continuous Noisy-OR (Law of Total Probability) decomposition:

    1. Pure-chromatin local openness ``P(open_i) = expit((pi / sqrt(3)) * (z_open_i - c_open))`` where ``c_open`` solves
       ``mean_{ctrl u {0}} expit((pi / sqrt(3)) * (z_open - c_open)) = alpha`` strictly on chromatin cleavage z-scores
       (zero sequence input; immune to closed-chromatin sequence repeats).
    2. Thermodynamic mass-action occupancy ``P(occ_i) = expit((s_chrom_i - c_chrom) + seq_term_i)`` where
       ``c_chrom`` solves ``mean_{ctrl u {s_chrom_bg}} expit(s_chrom - c_chrom) = alpha`` strictly on
       chromatin cleavage density and ``seq_term_i`` is centered at its 1D-DP mean-field i.i.d.-base focal
       exceedance baseline. When ``z_abs`` is supplied, ``z_open = min(z_rel, z_abs)`` requires both
       local and absolute openness enrichment across all control counts.
    3. Direct steric footprint detection ``p_A = P(open_i) * [pi_i * (1 - B(q_i))] / [pi_i + (1 - pi_i) * B(q_i)]``
       with Sellke-Bayarri-Berger ``B(q) = min(1, -e * q * ln(q))`` for ``q < 1/e`` (``1`` for ``q >= 1/e``)
       and pure multiplicative mass-action prior ``pi_i = alpha * P(occ_i)``, combined via the Law of Total Probability
       with residual dynamic occupancy ``alpha * P(occ_i)``:
           ``p_bind = 1_{M >= min_cuts} * [p_A + (1 - p_A) * alpha * P(occ_i)]``.
       Whenever ``q >= 1/e`` (no steric footprint), ``p_A = 0`` continuously and ``p_bind <= alpha``.
    """
    from scipy.optimize import brentq as _brentq_sbb
    from scipy.special import expit as _expit_sbb

    z_f = np.asarray(z_fp, dtype=np.float64)
    z_v = np.asarray(z_vspan, dtype=np.float64)
    z_a = np.asarray(z_acc, dtype=np.float64)
    q_raw = np.asarray(qvals, dtype=np.float64)
    tot = np.asarray(M_acc_all, dtype=np.float64)
    n = int(z_f.size)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    a_prior = float(np.clip(alpha, 1e-12, 0.5))
    logit_1ma = float(np.log((1.0 - a_prior) / a_prior))

    valid_site = np.isfinite(z_f) & np.isfinite(q_raw) & (tot >= float(min_cuts))
    q_clip = np.where(valid_site, np.clip(q_raw, 1e-300, 1.0), 1.0)
    z_f_clean = np.where(np.isfinite(z_f), z_f, 0.0)
    z_v_clean = np.where(np.isfinite(z_v), z_v, -10.0)
    z_a_clean = np.where(np.isfinite(z_a), z_a, -10.0)
    z_rel = np.maximum(z_a_clean, z_v_clean)

    cl = np.asarray(is_closed_ctrl, dtype=bool) & np.isfinite(z_rel)
    if z_abs is not None:
        z_ab_clean = np.where(np.isfinite(z_abs), np.asarray(z_abs, dtype=np.float64), 0.0)
        z_open = np.minimum(z_rel, z_ab_clean)
    else:
        z_open = z_rel

    _rtol = 4.0 * float(np.finfo(np.float64).eps)
    z_ctrl = np.sort(np.concatenate(([0.0], z_open[cl])))
    _open_slope = float(np.pi / np.sqrt(3.0))
    lo_op = float(z_ctrl[0]) - (1.0 / _open_slope) * logit_1ma - 4.0
    hi_op = float(z_ctrl[-1]) + (1.0 / _open_slope) * logit_1ma + 4.0
    c_open = float(_brentq_sbb(lambda c: float(np.mean(_expit_sbb(_open_slope * (z_ctrl - c)))) - a_prior, lo_op, hi_op, xtol=1e-15, rtol=_rtol))
    p_open = _expit_sbb(_open_slope * (z_open - c_open))

    sch = z_rel if s_chrom is None else np.where(np.isfinite(s_chrom), np.asarray(s_chrom, dtype=np.float64), float(s_chrom_bg))
    seq_t = np.zeros(n, dtype=np.float64) if seq_term is None else np.where(np.isfinite(seq_term), np.asarray(seq_term, dtype=np.float64), 0.0)
    sc_ctrl = np.sort(np.concatenate(([float(s_chrom_bg)], sch[cl])))
    lo_ch = float(sc_ctrl[0]) - logit_1ma - 4.0
    hi_ch = float(sc_ctrl[-1]) + logit_1ma + 4.0
    c_chrom = float(_brentq_sbb(lambda c: float(np.mean(_expit_sbb(sc_ctrl - c))) - a_prior, lo_ch, hi_ch, xtol=1e-15, rtol=_rtol))
    p_occ = _expit_sbb((sch - c_chrom) + seq_t)

    sbb_b = np.where(q_clip < (1.0 / np.e), np.minimum(1.0, -np.e * q_clip * np.log(q_clip)), 1.0)
    pi_i = np.clip(a_prior * p_occ, 1e-15, 1.0 - 1e-15)
    p_a = p_open * ((pi_i * (1.0 - sbb_b)) / (pi_i + (1.0 - pi_i) * sbb_b))
    p_bind = np.where(valid_site, p_a + (1.0 - p_a) * (a_prior * p_occ), 0.0)
    occ_score = np.where(valid_site, z_f_clean, 0.0)
    return p_bind, occ_score


def _dedup_frags_96bit(frags: np.ndarray, lib=None) -> np.ndarray:
    """In-place 96-bit (int32) or 192-bit (int64) (start, end, cell_id) PCR duplicate removal."""
    if frags.shape[0] <= 1:
        return frags
    if frags.dtype == np.int64:
        if lib is not None and hasattr(lib, "intaglio_dedup_frags_inplace_i64"):
            if not frags.flags.writeable or not frags.flags.c_contiguous:
                frags = np.ascontiguousarray(frags, dtype=np.int64).copy()
            n_uniq = int(
                lib.intaglio_dedup_frags_inplace_i64(
                    frags.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    ctypes.c_int64(frags.shape[0]),
                )
            )
            return frags[:n_uniq] if n_uniq < frags.shape[0] else frags
        f_c = np.ascontiguousarray(frags, dtype=np.int64)
        f_view = f_c.view(np.dtype([("s", "<i8"), ("e", "<i8"), ("c", "<i8")])).ravel()
        u = np.unique(f_view)
        return np.ascontiguousarray(u.view(np.int64).reshape(-1, 3))
    if lib is not None and hasattr(lib, "intaglio_dedup_frags_inplace"):
        if not frags.flags.writeable or not frags.flags.c_contiguous or frags.dtype != np.int32:
            frags = np.ascontiguousarray(frags, dtype=np.int32).copy()
        n_uniq = int(
            lib.intaglio_dedup_frags_inplace(
                frags.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(frags.shape[0]),
            )
        )
        return frags[:n_uniq] if n_uniq < frags.shape[0] else frags
    f_c = np.ascontiguousarray(frags, dtype=np.int32)
    f_view = f_c.view(np.dtype([("s", "<i4"), ("e", "<i4"), ("c", "<i4")])).ravel()
    u = np.unique(f_view)
    return np.ascontiguousarray(u.view(np.int32).reshape(-1, 3))


def _canonical_motif(m: MotifPWM) -> MotifPWM:
    """Use one canonical orientation for double-strand arithmetic."""
    forward = (m.prob, m.log_odds, m.ic)
    reverse = (m.prob[::-1, ::-1], m.log_odds[::-1, ::-1], m.ic[::-1])

    def _key(orientation):
        return tuple(np.asarray(x, dtype="<f8").tobytes() for x in orientation)

    chosen = min((forward, reverse), key=_key)
    return MotifPWM(
        m.motif_id,
        m.tf_name,
        *(np.ascontiguousarray(x) for x in chosen),
        m.max_score,
        m.threshold,
    )


def _pair_inventory(left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return lexicographically sorted (left, right) and (right, left) int32 pair arrays."""
    def _sp(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return np.zeros((0, 2), dtype=np.int32)
        ord_i = np.lexsort((y, x))
        return np.ascontiguousarray(np.column_stack((x[ord_i], y[ord_i])), dtype=np.int32)

    return _sp(left, right), _sp(right, left)


def footprint_tfs(
    dataset: ChromatinDataset,
    tn5_model: Tn5BiasModel,
    motifs: Sequence[MotifPWM],
    cell_mask: Optional[np.ndarray] = None,
    chroms: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    max_sites_per_motif_chrom: Optional[int] = None,
    calibrate_to_genome_gc: bool = True,
    seed: int = 0,
    out_dir: Optional[str | Path] = None,
    use_decoy_null: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate base-pair TF protection and binding via finite Tn5 chemistry and matched mates.

    Uses the 21-bp finite strand-symmetric Tn5 cleavage field, conditional matched-mate
    molecular marks with exact compensated-Poisson Fourier tail bounds, chromosome-held-out
    sequence affinity and axial contrast, and sequence-neutral Frechet lower-bound
    competition. Sites outside open accessible elements have ``p_bind <= alpha`` and
    ``fp_qvalue == 1.0``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between zero and one")
    del seed, use_decoy_null
    lib = get_native_lib()
    if lib is None or dataset.shard_dir is None or dataset.fasta_path is None:
        raise ValueError("footprint_tfs requires raw fragment shards, FASTA path, and native core.")
    open_places = call_accessible_elements(dataset, cell_mask, alpha)
    open_places = open_places[open_places["significant"]]

    from ._fasta import open_fasta

    emp_gc = _dataset_empirical_gc(dataset)
    motifs_canon = [_canonical_motif(m) for m in motifs]
    motifs_use = (
        recalibrate_motifs_for_gc(motifs_canon, emp_gc)
        if (calibrate_to_genome_gc and abs(emp_gc - 0.5) > 0.01)
        else list(motifs_canon)
    )

    nfr_max = int(dataset.physics.nfr_upper_bp)
    h_short = dataset.physics.len_hist[: nfr_max + 1].astype(np.float64)
    if h_short.sum() <= 0:
        h_short = np.ones(nfr_max + 1, dtype=np.float64)
    h_short /= h_short.sum()
    lens_grid = np.arange(nfr_max + 1, dtype=np.float64)
    mu_l_short = float(np.sum(h_short * lens_grid))
    sd_l_short = float(np.sqrt(max(float(np.sum(h_short * ((lens_grid - mu_l_short) ** 2))), 1.0)))
    r_harm = int(round(4.0 * max(mu_l_short * max(float(nfr_max) - mu_l_short, 0.0), 0.0) / max(float(nfr_max), 1.0)))
    base_radius = min(nfr_max, int(round(mu_l_short + sd_l_short)), r_harm)
    panels: Dict[int, List[MotifPWM]] = {}
    for motif in motifs_use:
        support = len(motif.ic) // 2 + int(np.ceil(3.5 * 4.5)) + 1
        panels.setdefault(max(base_radius, support), []).append(motif)

    use_emp_bg = calibrate_to_genome_gc and abs(emp_gc - 0.5) > 0.01
    bg_probs_scan = (
        (0.5 * (1.0 - emp_gc), 0.5 * emp_gc, 0.5 * emp_gc, 0.5 * (1.0 - emp_gc))
        if use_emp_bg
        else (0.25, 0.25, 0.25, 0.25)
    )

    if cell_mask is not None:
        m_sub = np.asarray(cell_mask, dtype=bool).ravel()
        if hasattr(dataset.X_leaf, "iter_row_chunks"):
            col_tot = np.zeros(dataset.X_leaf.shape[1], dtype=np.float64)
            for r0, r1, Xc in dataset.X_leaf.iter_row_chunks():
                m_c = m_sub[r0:r1]
                if np.any(m_c):
                    col_tot += np.asarray(Xc[m_c].sum(axis=0)).ravel().astype(np.float64)
        else:
            X_csr_m = dataset.X_leaf if sp.isspmatrix_csr(dataset.X_leaf) else dataset.X_leaf.tocsr()
            col_tot = np.zeros(X_csr_m.shape[1], dtype=np.float64)
            for r0 in range(0, X_csr_m.shape[0], 4096):
                r1 = min(X_csr_m.shape[0], r0 + 4096)
                m_c = m_sub[r0:r1]
                if np.any(m_c):
                    col_tot += np.asarray(X_csr_m[r0:r1][m_c].sum(axis=0)).ravel().astype(np.float64)
    else:
        col_tot = np.asarray(dataset.X_leaf.sum(axis=0)).ravel().astype(np.float64)
    pos_c = col_tot[col_tot > 0]
    med_c = float(np.median(pos_c)) if pos_c.size > 0 else 1.0
    mean_c = float(np.mean(pos_c)) if pos_c.size > 0 else 1.0
    open_thr = max(3.0, mean_c + 3.0 * np.sqrt(max(mean_c, 1.0)))
    is_open_leaf = col_tot >= open_thr
    is_closed_leaf = (col_tot > 0.0) & (col_tot <= med_c + np.sqrt(max(med_c, 1.0)))
    med_c_bg = med_c

    target_chroms = list(chroms) if chroms is not None else list(dataset.chroms)
    frames = []
    with open_fasta(str(dataset.fasta_path)) as fa:
        for radius, panel in panels.items():
            sites_df = _measure_panel(
                dataset, tn5_model, cell_mask, open_places, target_chroms, alpha, lib, fa,
                panel, nfr_max, radius, max_sites_per_motif_chrom, bg_probs_scan,
                is_open_leaf, is_closed_leaf, med_c_bg,
            )
            if sites_df is not None:
                frames.append(sites_df)

    if not frames:
        empty_s = pd.DataFrame(
            columns=[
                "chrom", "center", "motif_id", "tf_name", "total_cuts",
                "z_fp", "z_vspan", "z_acc", "p_bind", "fp_qvalue", "fp_significant",
            ]
        )
        empty_sum = pd.DataFrame(
            columns=["tf_name", "motif_id", "n_sites", "n_fp_significant", "mean_z_fp", "mean_p_bind"]
        )
        return empty_s, empty_sum

    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    # Apply the open-place accessibility gate strictly after per-motif fitting and testing.
    elsewhere = ~lies_within(open_places, df["chrom"].to_numpy(), df["center"].to_numpy())
    df.loc[elsewhere, "p_bind"] = np.minimum(df.loc[elsewhere, "p_bind"].to_numpy(), alpha)
    df.loc[elsewhere, "fp_qvalue"] = 1.0
    df["fp_significant"] = df["fp_qvalue"] <= alpha

    summary = (
        df.groupby(["tf_name", "motif_id"], sort=False)
        .agg(
            n_sites=("center", "size"),
            n_open_sites=("is_closed_ctrl", lambda s: int((~s).sum())),
            n_fp_significant=("fp_significant", "sum"),
            mean_z_fp=("z_fp", "mean"),
            mean_z_fp_open=(
                "z_fp",
                lambda s: float(s.iloc[np.flatnonzero(~df.loc[s.index, "is_closed_ctrl"].values)].mean())
                if (~df.loc[s.index, "is_closed_ctrl"].values).any()
                else 0.0,
            ),
            mean_p_bind=("p_bind", "mean"),
        )
        .reset_index()
    )

    if out_dir is not None:
        from .export import export_footprint_beds
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        for mid, sub_df in df.groupby("motif_id", sort=False):
            safe_id = str(mid).replace("/", "_")
            sub_df.to_csv(od / f"{safe_id}_sites.tsv.gz", sep="\t", index=False, compression="gzip")
        motif_widths = {str(m.motif_id): int(m.prob.shape[0]) for m in motifs}
        export_footprint_beds(df, od, motif_widths=motif_widths, alpha=alpha, chrom_order=dataset.chroms)

    return df, summary


def _measure_panel(
    dataset: ChromatinDataset,
    tn5_model: Tn5BiasModel,
    cell_mask: Optional[np.ndarray],
    open_places: pd.DataFrame,
    target_chroms: List[str],
    alpha: float,
    lib,
    fa,
    motifs_scan: List[MotifPWM],
    nfr_max: int,
    R_nfr: int,
    max_sites_per_motif_chrom: Optional[int],
    bg_probs_scan: Tuple[float, float, float, float],
    is_open_leaf: np.ndarray,
    is_closed_leaf: np.ndarray,
    med_c_bg: float,
) -> Optional[pd.DataFrame]:
    """Measure and score a panel of motifs sharing one physical window radius."""
    win_len = 2 * R_nfr + 1
    steric_kernels_fwd = [_steric_kernel_for_motif(m, R_nfr, sigma_tn5=4.5) for m in motifs_scan]
    steric_kernels_rev = [
        _steric_kernel_for_motif(
            MotifPWM(
                m.motif_id, m.tf_name,
                m.prob[::-1, ::-1], m.log_odds[::-1, ::-1], m.ic[::-1],
                m.max_score, m.threshold,
            ),
            R_nfr,
            sigma_tn5=4.5,
        )
        for m in motifs_scan
    ]
    half_widths = [max(3, m.prob.shape[0] // 2) for m in motifs_scan]
    ln2 = float(np.log(2.0))
    lo_nats_pairs = [
        (
            np.ascontiguousarray(m.log_odds.astype(np.float32) * ln2, dtype=np.float32),
            np.ascontiguousarray(m.log_odds[::-1, ::-1].astype(np.float32) * ln2, dtype=np.float32),
        )
        for m in motifs_scan
    ]
    motif_kl_scale = [
        (2.0 / np.sqrt(kl)) if (kl := _motif_kl_nats(m)) > 1e-12 else 0.0
        for m in motifs_scan
    ]
    motif_a_bg = [_mean_field_focal_exceedance_logz(m, bg_probs_scan, nfr_max) for m in motifs_scan]

    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
    n_chroms_total = len(dataset.chroms)
    med_leaf_w = float(np.median(dataset.leaf_width_bp)) if dataset.leaf_width_bp.size > 0 else float(win_len)
    T_bg_prior = 2.0 * med_c_bg * float(win_len) / max(med_leaf_w, 1.0)
    p_acc0 = float(win_len) / float(10 * R_nfr + 1)

    all_rows = []
    records: List[List[Tuple]] = [[] for _ in motifs_scan]
    start = 0
    fp_fields = getattr(tn5_model, "_footprint_fields", None)

    for cname in target_chroms:
        if cname not in chr_to_cid or cname not in fa:
            continue
        cid = chr_to_cid[cname]
        frags_mm = read_chrom_shard(dataset.shard_dir, cid, n_chroms_total, memmap=True)
        if frags_mm.shape[0] == 0:
            continue
        cdtype = np.int64 if frags_mm.dtype == np.int64 else np.int32
        frags = np.ascontiguousarray(
            frags_mm[cell_mask[frags_mm[:, 2]]] if cell_mask is not None else frags_mm,
            dtype=cdtype,
        )
        if frags.shape[0] == 0:
            continue
        frags = _dedup_frags_96bit(frags, lib)

        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = read_chrom_sequence(fa, cname, clen)

        # Center coordinates around chromosome midpoint to preserve signed 32-bit headroom.
        origin = clen // 2
        tL = np.ascontiguousarray((frags[:, 0].astype(np.int64) - origin + int(tn5_model.shift_L)).astype(np.int32))
        tR = np.ascontiguousarray((frags[:, 1].astype(np.int64) - origin + int(tn5_model.shift_R)).astype(np.int32))
        admitted_start = int(R_nfr + 12 - origin)
        admitted_end = int(clen - R_nfr - 12 - origin)

        cuts = np.concatenate([tL, tR])
        cuts = cuts[(cuts >= admitted_start) & (cuts < admitted_end)]
        cuts.sort()
        if cuts.size == 0:
            continue

        inv_a, inv_b = _pair_inventory(tL, tR)
        gap = tR.astype(np.int64) - tL.astype(np.int64)
        smask = np.abs(gap) <= max(nfr_max, 2 * R_nfr)
        if np.any(smask):
            s_mid = (tL[smask] + (gap[smask] >> 1)).astype(np.int32)
            order = np.argsort(s_mid, kind="stable")
            s_mid = np.ascontiguousarray(s_mid[order], dtype=np.int32)
            s_tL = np.ascontiguousarray(tL[smask][order], dtype=np.int32)
            s_tR = np.ascontiguousarray(tR[smask][order], dtype=np.int32)
        else:
            s_mid = np.zeros(0, dtype=np.int32)
            s_tL = np.zeros(0, dtype=np.int32)
            s_tR = np.zeros(0, dtype=np.int32)

        cmask = dataset.leaf_chrom_idx == cid
        op_chr = open_places[open_places["chrom"] == cname] if len(open_places) > 0 else open_places
        op_s_chr = op_chr["start"].to_numpy(dtype=np.int64) if len(op_chr) > 0 else np.zeros(0, dtype=np.int64)
        op_e_chr = op_chr["end"].to_numpy(dtype=np.int64) if len(op_chr) > 0 else np.zeros(0, dtype=np.int64)
        open_idx = np.flatnonzero(cmask & is_open_leaf)
        closed_idx = np.flatnonzero(cmask & is_closed_leaf)
        if op_s_chr.size > 0 and closed_idx.size > 0:
            ord_op = np.argsort(op_s_chr)
            op_s_chr = op_s_chr[ord_op]
            op_e_chr = op_e_chr[ord_op]
            op_e_max = np.maximum.accumulate(op_e_chr)
            cl_s = dataset.leaf_start_bp[closed_idx]
            cl_e = cl_s + dataset.leaf_width_bp[closed_idx]
            pos_op = np.searchsorted(op_s_chr, cl_e, side="left") - 1
            in_op = (pos_op >= 0) & (op_e_max[np.maximum(pos_op, 0)] > cl_s)
            closed_idx = closed_idx[~in_op]
        if closed_idx.size > max(3000, open_idx.size + op_s_chr.size):
            step = max(1, closed_idx.size // max(3000, open_idx.size + op_s_chr.size))
            closed_idx = closed_idx[::step]
        scan_idx = np.sort(np.concatenate([open_idx, closed_idx]))
        if scan_idx.size == 0 and op_s_chr.size == 0:
            scan_idx = np.flatnonzero(cmask)
        if scan_idx.size == 0 and op_s_chr.size == 0:
            continue

        r_s_parts = [np.maximum(R_nfr + 12, dataset.leaf_start_bp[scan_idx] - R_nfr)] if scan_idx.size > 0 else []
        r_e_parts = [
            np.minimum(clen - R_nfr - 12, dataset.leaf_start_bp[scan_idx] + dataset.leaf_width_bp[scan_idx] + R_nfr)
        ] if scan_idx.size > 0 else []
        if op_s_chr.size > 0:
            r_s_parts.append(np.maximum(R_nfr + 12, op_s_chr - R_nfr))
            r_e_parts.append(np.minimum(clen - R_nfr - 12, op_e_chr + R_nfr))
        r_starts = np.concatenate(r_s_parts)
        r_ends = np.concatenate(r_e_parts)
        active = r_starts < r_ends
        if not np.any(active):
            continue
        r_starts, r_ends = r_starts[active], r_ends[active]

        raw_os = (
            np.concatenate([dataset.leaf_start_bp[open_idx], op_s_chr])
            if op_s_chr.size > 0
            else dataset.leaf_start_bp[open_idx]
        )
        raw_oe = (
            np.concatenate([dataset.leaf_start_bp[open_idx] + dataset.leaf_width_bp[open_idx], op_e_chr])
            if op_s_chr.size > 0
            else (dataset.leaf_start_bp[open_idx] + dataset.leaf_width_bp[open_idx])
        )
        open_starts, open_ends = (
            _merge_spans(raw_os, raw_oe, clen)
            if raw_os.size > 0
            else (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
        )

        hits_map = scan_motifs_in_regions(
            seq_bytes, r_starts, r_ends, motifs_scan, max_sites_per_motif_chrom=max_sites_per_motif_chrom
        )
        if not hits_map:
            continue

        chrom_lut = np.ascontiguousarray(_BASE_LUT[np.frombuffer(seq_bytes, dtype=np.uint8)], dtype=np.int8)

        # Prepare per-chromosome finite 21-bp packed field (or legacy k-mer fallback if manually constructed)
        use_finite = fp_fields is not None and (cname in fp_fields or None in fp_fields)
        if use_finite:
            dose_c, field_c = fp_fields.get(cname, fp_fields[None])
            packed_c = pack_field_table(lib, field_c)
            b_track = None
        else:
            ms, me = _merge_spans(np.maximum(0, r_starts - R_nfr), np.minimum(clen, r_ends + R_nfr), clen)
            b_track = tn5_model.score_chrom_track(seq_bytes, ms, me, holdout_chrom=cname)
            dose_c, packed_c = 0.0, None

        for m_idx, (centers, pwm_sc, strands) in hits_map.items():
            ok = (centers >= R_nfr + 12) & (centers < clen - R_nfr - 12)
            centers = np.ascontiguousarray(centers[ok], dtype=np.int64)
            pwm_sc = pwm_sc[ok]
            st_ok = strands[ok]
            if centers.size == 0:
                continue

            if use_finite:
                site_b = predict_site_bias(lib, seq_bytes, centers, R_nfr, dose_c, packed_c)
            else:
                site_b = np.ascontiguousarray(
                    tn5_model.score_sequence_windows(
                        seq_bytes, centers, R_nfr, holdout_chrom=cname, precomputed_track=b_track
                    ),
                    dtype=np.float32,
                )

            kf = steric_kernels_fwd[m_idx].astype(np.float64)
            kr = steric_kernels_rev[m_idx].astype(np.float64)
            km = 0.5 * (kf + kr)
            k_st = np.empty((centers.size, win_len), dtype=np.float64)
            k_st[st_ok > 0] = kf
            k_st[st_ok < 0] = kr
            if np.any(st_ok == 0):
                k_st[st_ok == 0] = km
            k_st = np.ascontiguousarray(k_st, dtype=np.float64)
            hw_arr = np.full(centers.size, half_widths[m_idx], dtype=np.int32)
            relative = np.ascontiguousarray((centers.astype(np.int64) - origin).astype(np.int32))

            out_raw = np.empty((centers.size, 14), dtype=np.float64)
            out_cert = np.empty((centers.size, 20), dtype=np.float64)
            status = int(
                lib.intaglio_fp_mate_marks(
                    inv_a.ctypes.data, inv_b.ctypes.data, int(inv_a.shape[0]),
                    relative.ctypes.data, int(centers.size), int(R_nfr),
                    site_b.ctypes.data, k_st.ctypes.data,
                    int(admitted_start), int(admitted_end),
                    out_raw.ctypes.data, out_cert.ctypes.data,
                )
            )
            if status:
                raise ArithmeticError(f"Inconsistent matched-mate footprint data (status {status})")

            out_T = np.empty(centers.size, dtype=np.int32)
            out_Nsp = np.empty(centers.size, dtype=np.int32)
            out_Nloc = np.empty(centers.size, dtype=np.int32)
            out_Nout = np.empty(centers.size, dtype=np.int32)
            span_mean = np.empty(centers.size, dtype=np.float64)
            span_var = np.empty(centers.size, dtype=np.float64)
            lib.intaglio_fp_span_counts(
                cuts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(cuts.size),
                s_mid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_tL.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_tR.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int64(s_mid.size),
                relative.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                hw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(centers.size),
                ctypes.c_int32(R_nfr),
                ctypes.c_int32(nfr_max),
                out_T.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nsp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nloc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_Nout.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                span_mean.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                span_var.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )

            moments = np.column_stack((out_raw[:, 2:4], out_raw[:, 6:14], span_mean, span_var))

            if open_starts.size > 0:
                pos_o = np.searchsorted(open_starts, centers, side="right") - 1
                in_open = (pos_o >= 0) & (centers < open_ends[np.clip(pos_o, 0, open_ends.size - 1)])
            else:
                in_open = np.zeros(centers.size, dtype=bool)

            m_obj = motifs_scan[m_idx]
            lo_f_n, lo_r_n = lo_nats_pairs[m_idx]
            out_logZ = np.empty(centers.size, dtype=np.float64)
            if hasattr(lib, "intaglio_nfr_partition_sites"):
                pad_z = int(nfr_max) + int(lo_f_n.shape[0]) + 32
                if int(centers.max()) <= np.iinfo(np.int32).max - pad_z:
                    c_i32 = np.ascontiguousarray(centers, dtype=np.int32)
                    lib.intaglio_nfr_partition_sites(
                        chrom_lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                        ctypes.c_int64(chrom_lut.size),
                        c_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        ctypes.c_int32(c_i32.size),
                        lo_f_n.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        lo_r_n.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_int32(lo_f_n.shape[0]),
                        ctypes.c_int32(nfr_max),
                        out_logZ.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                else:
                    win_bp = 1_500_000_000
                    n_lut = int(chrom_lut.size)
                    for w0 in range(0, n_lut, win_bp):
                        w1 = min(n_lut, w0 + win_bp)
                        m = (centers >= w0) & (centers < w1)
                        if not np.any(m):
                            continue
                        p0 = max(0, w0 - pad_z)
                        p1 = min(n_lut, w1 + pad_z)
                        sub_lut = np.ascontiguousarray(chrom_lut[p0:p1], dtype=np.int8)
                        loc_c = np.ascontiguousarray(centers[m] - p0, dtype=np.int32)
                        sub_z = np.empty(loc_c.size, dtype=np.float64)
                        lib.intaglio_nfr_partition_sites(
                            sub_lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                            ctypes.c_int64(sub_lut.size),
                            loc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            ctypes.c_int32(loc_c.size),
                            lo_f_n.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            lo_r_n.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            ctypes.c_int32(lo_f_n.shape[0]),
                            ctypes.c_int32(nfr_max),
                            sub_z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        )
                        out_logZ[m] = sub_z
            else:
                out_logZ = _nfr_partition_sites_numpy(chrom_lut, centers, lo_f_n, lo_r_n, nfr_max)

            width = len(m_obj.ic)
            focal = chrom_lut[centers[:, None] + np.arange(width) - width // 2]
            if np.any(focal < 0):
                raise ValueError("A scanned motif contains an unknown base")

            records[m_idx].append((cname, start, out_raw, moments, out_cert, focal, out_logZ))
            start += len(centers)

            p_span = np.divide(span_mean, out_Nloc, where=out_Nloc > 0, out=np.zeros(centers.size, dtype=np.float64))
            pwm_norm = (pwm_sc - m_obj.threshold) / max(m_obj.max_score - m_obj.threshold, 1e-6)
            all_rows.append(
                {
                    "chrom": cname,
                    "center": centers,
                    "motif_id": m_obj.motif_id,
                    "tf_name": m_obj.tf_name,
                    "pwm_score": pwm_sc.astype(np.float32),
                    "pwm_norm": pwm_norm.astype(np.float32),
                    "U_fp": out_raw[:, 0],
                    "V_fp_pois": out_raw[:, 1],
                    "total_cuts": out_T,
                    "n_span": out_Nsp,
                    "n_local_short": out_Nloc,
                    "n_outer_cuts": out_Nout,
                    "p_span_geom": p_span.astype(np.float32),
                    "is_closed_ctrl": ~in_open,
                }
            )

    if not all_rows:
        return None

    text = ("chrom", "motif_id", "tf_name")
    sizes = [len(row["center"]) for row in all_rows]
    fields = {}
    for name in list(all_rows[0]):
        parts = [row.pop(name) for row in all_rows]
        fields[name] = (
            np.repeat(np.asarray(parts, dtype=object), sizes)
            if name in text
            else np.concatenate(parts)
        )
    del all_rows, parts

    z_fp, z_vspan, z_acc, qvals, p_bind = np.empty((5, start), dtype=np.float64)
    with _single_thread_blas():
        for j, parts in enumerate(records):
            if not parts:
                continue
            parts.sort(key=lambda row: row[0])
            groups, indices = [], []
            offset = 0
            for _, at, r14, _, _, _, _ in parts:
                indices.append(np.arange(at, at + len(r14)))
                groups.append(np.arange(offset, offset + len(r14)))
                offset += len(r14)
            idx = np.concatenate(indices)
            raw14 = np.concatenate([row[2] for row in parts])
            mom = np.concatenate([row[3] for row in parts])
            cert = np.concatenate([row[4] for row in parts])
            dna = np.concatenate([row[5] for row in parts])
            log_z = np.concatenate([row[6] for row in parts])
            parts.clear()
            z_fp[idx], z_vspan[idx], z_acc[idx], qvals[idx], p_bind[idx] = score_motif_shift_reference(
                fields, idx, groups, dna, motifs_scan[j].log_odds,
                raw14, mom, cert, log_z,
                motif_a_bg[j], motif_kl_scale[j], p_acc0, T_bg_prior, alpha,
            )

    fields["z_fp"] = z_fp.astype(np.float32)
    fields["z_vspan"] = z_vspan.astype(np.float32)
    fields["z_acc"] = z_acc.astype(np.float32)
    fields["occupancy_score"] = z_fp
    fields["p_bind"] = p_bind
    fields["fp_qvalue"] = qvals
    fields["fp_significant"] = qvals <= alpha
    return pd.DataFrame(fields)


def differential_footprinting(
    dataset: ChromatinDataset,
    tn5_model: Tn5BiasModel,
    motifs: Sequence[MotifPWM],
    group_a: np.ndarray,
    group_b: Optional[np.ndarray] = None,
    chroms: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    calibrate_to_genome_gc: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Two-condition peak-free differential TF footprinting (contrasting Tn5-deconvolved occupancy A vs B).

    Computes per-site steric depletion rate difference delta = (U_A/T_A) - (U_B/T_B) using a paired-end
    Cauchy-Schwarz variance upper bound (2 cuts/fragment), moderated per-cut variance (d0=10),
    closed-control dispersion floor, and fragment-df Student-t reference, plus per-TF paired shift and BH FDR.
    """
    n_cells = dataset.X_leaf.shape[0]
    m_a = np.asarray(group_a, dtype=bool).ravel()
    m_b = (~m_a) if group_b is None else (np.asarray(group_b, dtype=bool).ravel() & (~m_a))
    if m_a.size != n_cells or m_b.size != n_cells:
        raise ValueError("group_a / group_b length mismatch with dataset.X_leaf.shape[0].")

    sites_a, _ = footprint_tfs(
        dataset, tn5_model, motifs, cell_mask=m_a, chroms=chroms, alpha=alpha,
        calibrate_to_genome_gc=calibrate_to_genome_gc,
    )
    sites_b, _ = footprint_tfs(
        dataset, tn5_model, motifs, cell_mask=m_b, chroms=chroms, alpha=alpha,
        calibrate_to_genome_gc=calibrate_to_genome_gc,
    )
    empty_s = pd.DataFrame(columns=["chrom", "center", "motif_id", "tf_name", "delta_fp_rate", "z_diff", "pvalue", "qvalue", "significant"])
    empty_t = pd.DataFrame(columns=["tf_name", "motif_id", "n_tested_sites", "mean_delta_fp", "z_tf_diff", "pvalue", "qvalue", "significant"])
    if len(sites_a) == 0 or len(sites_b) == 0:
        return empty_s, empty_t

    key_cols = ["chrom", "center", "motif_id", "tf_name"]
    m_df = sites_a[key_cols + ["U_fp", "V_fp_pois", "total_cuts", "z_fp", "p_bind", "is_closed_ctrl"]].merge(
        sites_b[key_cols + ["U_fp", "V_fp_pois", "total_cuts", "z_fp", "p_bind", "is_closed_ctrl"]],
        on=key_cols,
        suffixes=("_a", "_b"),
    )
    m_df["is_closed_ctrl"] = m_df["is_closed_ctrl_a"].to_numpy(dtype=bool) & m_df["is_closed_ctrl_b"].to_numpy(dtype=bool)
    if len(m_df) == 0:
        return empty_s, empty_t

    TA = m_df["total_cuts_a"].to_numpy(dtype=np.float64)
    TB = m_df["total_cuts_b"].to_numpy(dtype=np.float64)
    UA = m_df["U_fp_a"].to_numpy(dtype=np.float64)
    UB = m_df["U_fp_b"].to_numpy(dtype=np.float64)
    VA_p = m_df["V_fp_pois_a"].to_numpy(dtype=np.float64)
    VB_p = m_df["V_fp_pois_b"].to_numpy(dtype=np.float64)

    ok = (TA >= 5.0) & (TB >= 5.0) & (VA_p > 1e-12) & (VB_p > 1e-12)
    # Static site-level Tn5 misspecification cancels in rA - rB at the same locus;
    # moderate per-cut variance v_site = V_pois / T toward motif median v_med (protects low-T spike sites!)
    v_per_cut = np.where(ok, 0.5 * (VA_p / np.maximum(TA, 1.0) + VB_p / np.maximum(TB, 1.0)), 0.0)
    rA = np.where(ok, UA / np.maximum(TA, 1.0), 0.0)
    rB = np.where(ok, UB / np.maximum(TB, 1.0), 0.0)
    # Compute per-motif v_med and closed-control dispersion sd_ctrl (prevents cross-motif scale pooling!)
    v_med_arr = np.full(len(m_df), 1e-2, dtype=np.float64)
    z_raw = np.zeros(len(m_df), dtype=np.float64)
    z_diff = np.zeros(len(m_df), dtype=np.float64)
    is_ctrl_all = m_df["is_closed_ctrl"].to_numpy(dtype=bool)
    for _, idx_m in m_df.groupby("motif_id", sort=False).indices.items():
        idx_arr = np.asarray(idx_m, dtype=np.intp)
        ok_m = ok[idx_arr]
        if not np.any(ok_m):
            continue
        vm = float(np.median(v_per_cut[idx_arr[ok_m]]))
        v_med_arr[idx_arr] = vm
        ta_m, tb_m, vp_m = TA[idx_arr], TB[idx_arr], v_per_cut[idx_arr]
        v_mod_m = np.maximum(vp_m, (10.0 * vm + (ta_m + tb_m) * vp_m) / (ta_m + tb_m + 10.0))
        var_m = np.where(ok_m, 2.0 * v_mod_m * (1.0 / np.maximum(ta_m, 1.0) + 1.0 / np.maximum(tb_m, 1.0)), 1.0)
        zr_m = np.where(ok_m, (rA[idx_arr] - rB[idx_arr]) / np.sqrt(np.maximum(var_m, 1e-12)), 0.0)
        z_raw[idx_arr] = zr_m
        ctrl_m = ok_m & is_ctrl_all[idx_arr]
        if int(ctrl_m.sum()) >= 50:
            zc = zr_m[ctrl_m]
            sd_m = max(1.0, float(np.median(np.abs(zc - np.median(zc))) * 1.4826))
        else:
            sd_m = 1.0
        z_diff[idx_arr] = zr_m / sd_m

    # Finite-sample Student-t reference distribution with effective fragment df df = max(2, 0.5*(TA + TB) - 2)
    df_frag = np.maximum(2.0, 0.5 * (TA + TB) - 2.0)
    p_site = np.where(ok, 2.0 * student_t.sf(np.abs(z_diff), df=df_frag), 1.0)

    q_site = np.ones(len(m_df), dtype=np.float64)
    if np.any(ok):
        pt = p_site[ok]
        ord_p = np.argsort(pt, kind="stable")
        ranks = np.arange(1, pt.size + 1, dtype=np.float64)
        qs = np.minimum(1.0, np.minimum.accumulate((pt[ord_p] * float(pt.size) / ranks)[::-1])[::-1])
        qt = np.empty_like(qs)
        qt[ord_p] = qs
        q_site[ok] = qt

    m_df["delta_fp_rate"] = (rA - rB).astype(np.float32)
    m_df["z_diff"] = z_diff.astype(np.float32)
    m_df["pvalue"] = p_site
    m_df["qvalue"] = q_site
    m_df["significant"] = (q_site <= alpha) & ok

    # Per-TF summary across open sites
    tf_rows = []
    for (tf_n, mid), sub in m_df.groupby(["tf_name", "motif_id"], sort=False):
        s_ok = sub[(sub["total_cuts_a"] >= 5) & (sub["total_cuts_b"] >= 5) & (~sub["is_closed_ctrl"])]
        if len(s_ok) < 2:
            s_ok = sub[(sub["total_cuts_a"] >= 5) & (sub["total_cuts_b"] >= 5)]
        n_s = len(s_ok)
        if n_s == 0:
            tf_rows.append((tf_n, mid, 0, 0.0, 0.0, 1.0))
            continue
        zd = s_ok["z_diff"].to_numpy(dtype=np.float64)
        dr = s_ok["delta_fp_rate"].to_numpy(dtype=np.float64)
        # Stouffer / empirical SE across sites (robust to site-level overdispersion)
        se_z = max(1.0, float(np.std(zd, ddof=1))) if n_s >= 2 else 1.0
        z_tf = float(np.mean(zd) * np.sqrt(n_s) / se_z)
        p_tf = float(2.0 * norm.sf(abs(z_tf)))
        tf_rows.append((tf_n, mid, n_s, float(np.mean(dr)), z_tf, p_tf))

    tf_df = pd.DataFrame(tf_rows, columns=["tf_name", "motif_id", "n_tested_sites", "mean_delta_fp", "z_tf_diff", "pvalue"])
    if len(tf_df) > 0:
        pt = tf_df["pvalue"].to_numpy(dtype=np.float64)
        ord_p = np.argsort(pt, kind="stable")
        ranks = np.arange(1, pt.size + 1, dtype=np.float64)
        qs = np.minimum(1.0, np.minimum.accumulate((pt[ord_p] * float(pt.size) / ranks)[::-1])[::-1])
        qt = np.empty_like(qs)
        qt[ord_p] = qs
        tf_df["qvalue"] = qt
        tf_df["significant"] = tf_df["qvalue"] <= alpha
        tf_df = tf_df.sort_values(by=["qvalue", "z_tf_diff"], ascending=[True, False], key=lambda s: np.abs(s) if s.name == "z_tf_diff" else s).reset_index(drop=True)
    return m_df, tf_df


def _fit_gc_cubic_in_acc_strata(
    gc_vals: np.ndarray,
    la_vals: np.ndarray,
    mass: np.ndarray,
    n_acc: int = 8,
    n_gc: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, np.ndarray, np.ndarray]:
    """Partition open chromatin into n_acc log-accessibility strata x n_gc GC bins with orthonormal cubic GC basis."""
    n = gc_vals.size
    q_a = np.unique(np.quantile(la_vals, np.linspace(0.0, 1.0, n_acc + 1))) if n >= 16 else np.array([0.0, 1.0])
    if q_a.size <= 2:
        acc_id = np.zeros(n, dtype=np.int32)
        n_a = 1
    else:
        acc_id = np.clip(np.digitize(la_vals, q_a[1:-1]), 0, q_a.size - 2).astype(np.int32)
        n_a = int(q_a.size - 1)

    q_g = np.unique(np.quantile(gc_vals, np.linspace(0.0, 1.0, n_gc + 1))) if n > 1 else np.array([0.0, 1.0])
    if q_g.size <= 2:
        gc_id = np.zeros(n, dtype=np.int32)
        n_g = 1
    else:
        gc_id = np.clip(np.digitize(gc_vals, q_g[1:-1]), 0, q_g.size - 2).astype(np.int32)
        n_g = int(q_g.size - 1)

    cell_2d = acc_id * n_g + gc_id
    g_w = np.bincount(gc_id, weights=mass, minlength=n_g).astype(np.float64)
    g_w_norm = g_w / max(float(g_w.sum()), 1e-12)
    g_bar = np.bincount(gc_id, weights=mass * gc_vals, minlength=n_g) / np.maximum(g_w, 1e-12)
    g_mu = float(np.sum(g_w_norm * g_bar))
    g_sd = max(float(np.sqrt(np.sum(g_w_norm * (g_bar - g_mu) ** 2))), 1e-6)
    g0 = (g_bar - g_mu) / g_sd

    raw = np.column_stack([g0, g0 ** 2, g0 ** 3])
    Q_cols = []
    for k in range(raw.shape[1]):
        v = raw[:, k].copy()
        v -= float(np.sum(g_w_norm * v))
        for q in Q_cols:
            v -= float(np.sum(g_w_norm * v * q)) * q
        nrm = float(np.sqrt(np.sum(g_w_norm * v * v)))
        if nrm > 1e-5:
            Q_cols.append(v / nrm)
    Q_gc = np.column_stack(Q_cols) if Q_cols else np.zeros((n_g, 1), dtype=np.float64)
    return acc_id, gc_id, cell_2d, n_a, n_g, g_w_norm, Q_gc


def compute_motif_deviations(
    dataset: ChromatinDataset,
    leaf_motif_affinity: sp.spmatrix,
    motif_names: Sequence[str],
    leaf_decoy_affinity: Optional[sp.spmatrix] = None,
    chunk_cells: int = 16384,
    seed: int = 0,
) -> pd.DataFrame:
    """Chunked, bounded-RAM (~10 GB at 500k x 800 motifs) analytical peak-free single-cell motif deviation z-scores.

    Conditions directly on each cell's observed open-weighted fragment mass across 8 log-accessibility
    strata while applying a smooth per-cell cubic Stieltjes exponential-family GC tilt across 16 fine GC
    bins inside every accessibility stratum. Zero 3D (n_cells, 8, n_motifs) dense OOM allocations!
    """
    X_in = dataset.X_leaf
    is_store = isinstance(X_in, CompactChromatinStore)
    n_cells, n_leaves = X_in.shape
    A = sp.csc_matrix(leaf_motif_affinity, dtype=np.float32)
    if A.shape[0] != n_leaves:
        raise ValueError(f"leaf_motif_affinity has {A.shape[0]} rows, expected {n_leaves} leaves.")
    n_motifs = A.shape[1]

    inv_fano_m = 1.0 / max(float(getattr(dataset, "count_fano_scale", 1.0)), 1.0)
    leaf_counts = np.asarray(X_in.sum(axis=0)).ravel().astype(np.float64) * inv_fano_m
    # Per-chromosome robust median background (immune to 0.4% chrM/repeat outlier tiles!)
    # PLUS cell-level Poisson excess-variance (sum(x^2) - sum(x) - sum(x)^2/n_cells) so rare-cell-type enhancers
    # stay positively weighted even when their bulk column sum sits near closed DNA!
    sum_x2 = np.zeros(n_leaves, dtype=np.float64)
    if is_store:
        for _, _, Xc in X_in.iter_row_chunks(chunk_cells, dtype=np.float32):
            Xc2 = Xc.astype(np.float64)
            Xc2.data = (Xc2.data * inv_fano_m) ** 2
            sum_x2 += np.asarray(Xc2.sum(axis=0)).ravel()
    else:
        X_csr_m = X_in if sp.isspmatrix_csr(X_in) else X_in.tocsr()
        for r0 in range(0, n_cells, chunk_cells):
            r1 = min(n_cells, r0 + chunk_cells)
            Xc2 = X_csr_m[r0:r1].astype(np.float64, copy=True)
            if Xc2.nnz > 0:
                Xc2.data = (Xc2.data * inv_fano_m) ** 2
                sum_x2 += np.asarray(Xc2.sum(axis=0)).ravel()
    def _closed_bg_1d_otsu(vals: np.ndarray) -> float:
        """Exact scale-invariant 1D Otsu closed-chromatin baseline on log(vals):
        returns the lower-mode median when bimodal (e.g. >50% open binary peak matrices),
        and the exact median when unimodal (e.g. Poisson/genome-wide tiles)."""
        if vals.size == 0:
            return 1.0
        med_v = float(np.median(vals))
        if vals.size < 16:
            return med_v
        lv = np.log(np.maximum(vals, 1e-12))
        lo_l, hi_l = float(lv.min()), float(lv.max())
        if hi_l - lo_l < 1.0:
            return med_v
        h_o, edges = np.histogram(lv, bins=64, range=(lo_l, hi_l))
        ctrs = 0.5 * (edges[:-1] + edges[1:])
        w_o = h_o.astype(np.float64)
        tot_w = float(w_o.sum())
        if tot_w <= 0.0:
            return med_v
        cw = np.cumsum(w_o)
        cm_s = np.cumsum(w_o * ctrs)
        tot_s = float(cm_s[-1])
        w0 = cw[:-1]; w1 = tot_w - w0
        ok = (w0 >= 0.05 * tot_w) & (w1 >= 0.05 * tot_w)
        if not np.any(ok):
            return med_v
        mu0 = np.where(ok, cm_s[:-1] / np.maximum(w0, 1.0), 0.0)
        mu1 = np.where(ok, (tot_s - cm_s[:-1]) / np.maximum(w1, 1.0), 0.0)
        bvar = np.where(ok, (w0 / tot_w) * (w1 / tot_w) * ((mu1 - mu0) ** 2), -1.0)
        best_i = int(np.argmax(bvar))
        # Exact Otsu variance-explained eta^2 = sigma_B^2 / sigma_T^2 > 0.5 separates true bimodal open/closed peaks
        tot_var = float(np.var(lv))
        if tot_var > 1e-12 and (float(bvar[best_i]) / tot_var) > 0.5 and (float(mu1[best_i] - mu0[best_i]) >= 1.0):
            thr_v = float(edges[best_i + 1])
            low_v = vals[lv <= thr_v]
            if low_v.size > 0:
                return float(np.median(low_v))
        return med_v

    bg_leaf = np.ones(n_leaves, dtype=np.float64)
    fano_bg = np.ones(n_leaves, dtype=np.float64)
    fano_leaf = sum_x2 / np.maximum(leaf_counts, 1e-12)
    pos_all = leaf_counts[leaf_counts > 0]
    bg_glob = _closed_bg_1d_otsu(pos_all)
    fano_glob = float(np.median(fano_leaf[leaf_counts > 0])) if pos_all.size > 0 else 1.0
    for cid_m in range(len(dataset.chroms)):
        cm = dataset.leaf_chrom_idx == cid_m
        if not np.any(cm):
            continue
        pm_c = cm & (leaf_counts > 0)
        bg_leaf[cm] = _closed_bg_1d_otsu(leaf_counts[pm_c]) if np.any(pm_c) else bg_glob
        fano_bg[cm] = float(np.median(fano_leaf[pm_c])) if np.any(pm_c) else fano_glob
    exc_bulk = np.maximum(0.0, leaf_counts - bg_leaf)
    # Unit-consistent (scaled counts) scale-invariant per-chromosome Fano excess
    fano_exc = np.maximum(0.0, (fano_leaf - fano_bg - leaf_counts / max(float(n_cells), 1.0)) / np.maximum(fano_bg, 1e-12))
    exc_disp = leaf_counts * fano_exc
    excess = np.maximum(exc_bulk, exc_disp)
    w_open = (excess / (excess + np.sqrt(np.maximum(bg_leaf, 1.0)))).astype(np.float64)
    if float(w_open.sum()) < 1.0:
        w_open = np.ones(n_leaves, dtype=np.float64)

    nz_w = w_open > 0.0
    wo_full = np.where(nz_w, w_open, 0.0).astype(np.float32)
    wo = w_open[nz_w]
    ct_o = leaf_counts[nz_w]
    gc_o = dataset.leaf_gc[nz_w].astype(np.float64)
    la_o = np.log1p(ct_o)
    n_o = int(wo.size)

    mass_o = ct_o * wo
    acc_id, gc_id, cell_2d, n_a, n_g, _, Q_gc = _fit_gc_cubic_in_acc_strata(gc_o, la_o, mass_o, n_acc=8, n_gc=16)
    n_2d = n_a * n_g

    # Zero-copy weighted strata counts N_i2d = X_in @ (wo_full * S_2d_full)!
    nz_idx = np.flatnonzero(nz_w).astype(np.int32)
    S_2d_w = sp.csc_matrix(
        ((wo * inv_fano_m).astype(np.float32), (nz_idx, cell_2d)),
        shape=(n_leaves, n_2d),
        dtype=np.float32,
    )
    N_i2d = np.zeros((n_cells, n_2d), dtype=np.float64)
    if is_store:
        for r0, r1, Xc in X_in.iter_row_chunks(chunk_cells, dtype=np.float32):
            prod = Xc @ S_2d_w
            N_i2d[r0:r1] = prod.toarray() if sp.issparse(prod) else prod
    else:
        X_csr = X_in if (sp.isspmatrix_csr(X_in) and X_in.dtype == np.float32) else X_in.tocsr().astype(np.float32)
        for r0 in range(0, n_cells, chunk_cells):
            r1 = min(n_cells, r0 + chunk_cells)
            prod = (X_csr if (r0 == 0 and r1 == n_cells) else X_csr[r0:r1]) @ S_2d_w
            N_i2d[r0:r1] = prod.toarray() if sp.issparse(prod) else prod

    N_iag = N_i2d.reshape(n_cells, n_a, n_g)
    N_ia = N_iag.sum(axis=2)
    n_tot_w = N_ia.sum(axis=1)

    mass_2d = np.bincount(cell_2d, weights=mass_o, minlength=n_2d).reshape(n_a, n_g).astype(np.float64)
    pi_base = mass_2d / np.maximum(mass_2d.sum(axis=1, keepdims=True), 1e-12)

    # Chunked 10-step Newton GC tilt fit (bounded RAM at 1M cells!)
    d_q = Q_gc.shape[1]
    eta = np.zeros((n_cells, d_q), dtype=np.float64)
    lam_eb = 0.25
    for r0 in range(0, n_cells, chunk_cells):
        r1 = min(n_cells, r0 + chunk_cells)
        N_ia_c = N_ia[r0:r1]
        s_gc_c = N_iag[r0:r1].sum(axis=1) @ Q_gc
        et_c = np.zeros((r1 - r0, d_q), dtype=np.float64)
        for _ in range(10):
            logits_g = np.clip(et_c @ Q_gc.T, -12.0, 12.0)
            logits_g -= logits_g.max(axis=1, keepdims=True)
            exp_g = np.exp(logits_g)
            w_iag = pi_base[None, :, :] * exp_g[:, None, :]
            p_iag_c = w_iag / np.maximum(w_iag.sum(axis=2, keepdims=True), 1e-15)
            mu_iaq = np.einsum("nag,gq->naq", p_iag_c, Q_gc)
            exp_s = np.einsum("na,naq->nq", N_ia_c, mu_iaq)
            grad = s_gc_c - exp_s - lam_eb * et_c
            QtpQ_ia = np.einsum("nag,gp,gq->napq", p_iag_c, Q_gc, Q_gc)
            cov_ia = QtpQ_ia - mu_iaq[:, :, :, None] * mu_iaq[:, :, None, :]
            H = np.einsum("na,napq->npq", N_ia_c, cov_ia)
            H[:, np.arange(d_q), np.arange(d_q)] += lam_eb + 1e-6
            step = np.clip(np.linalg.solve(H, grad[:, :, None])[:, :, 0], -1.5, 1.5)
            et_c += step
            if float(np.max(np.abs(step))) < 1e-4:
                break
        eta[r0:r1] = et_c

    mass_2d_flat = mass_2d.ravel()
    pi_cond = mass_o / np.maximum(mass_2d_flat[cell_2d], 1e-12)
    P_2d = sp.csc_matrix((pi_cond.astype(np.float32), (np.arange(n_o, dtype=np.int32), cell_2d)), shape=(n_o, n_2d))
    Pw_2d = sp.csc_matrix(((pi_cond * wo).astype(np.float32), (np.arange(n_o, dtype=np.int32), cell_2d)), shape=(n_o, n_2d))
    mean_wo_2d = np.asarray(Pw_2d.sum(axis=0)).ravel().astype(np.float64)
    mw_ag = mean_wo_2d.reshape(n_a, n_g)

    def _raw_analytical_z(M_full_sp: sp.csc_matrix) -> np.ndarray:
        """Chunked cell-block BLAS analytical z-scores (O(chunk * n_a * n_motifs) RAM instead of 250 GB OOM!)."""
        M_o = M_full_sp[nz_w, :].tocsc()
        n_m = M_o.shape[1]
        M_sq = M_o.copy()
        M_sq.data = M_sq.data ** 2
        # Right-scale full affinity by wo_full -> zero copy of X_in!
        M_w_full = sp.diags(wo_full, format="csc") @ M_full_sp

        mu_2d = np.asarray((P_2d.T @ M_o).toarray() if sp.issparse(P_2d.T @ M_o) else (P_2d.T @ M_o), dtype=np.float64)
        wm1_2d = np.asarray((Pw_2d.T @ M_o).toarray() if sp.issparse(Pw_2d.T @ M_o) else (Pw_2d.T @ M_o), dtype=np.float64)
        wm2_2d = np.asarray((Pw_2d.T @ M_sq).toarray() if sp.issparse(Pw_2d.T @ M_sq) else (Pw_2d.T @ M_sq), dtype=np.float64)
        mu_agm = mu_2d.reshape(n_a, n_g, n_m)
        wm1_agm = wm1_2d.reshape(n_a, n_g, n_m)
        wm2_agm = wm2_2d.reshape(n_a, n_g, n_m)

        Z_out = np.zeros((n_cells, n_m), dtype=np.float32)
        for r0 in range(0, n_cells, chunk_cells):
            r1 = min(n_cells, r0 + chunk_cells)
            Xc = X_in.row_chunk_csr(r0, r1, dtype=np.float32) if is_store else (X_csr if (r0 == 0 and r1 == n_cells) else X_csr[r0:r1])
            OM = Xc @ M_w_full
            O_c = np.asarray(OM.toarray() if sp.issparse(OM) else OM, dtype=np.float64) * inv_fano_m

            lg_c = np.clip(eta[r0:r1] @ Q_gc.T, -12.0, 12.0)
            lg_c -= lg_c.max(axis=1, keepdims=True)
            w_c = pi_base[None, :, :] * np.exp(lg_c)[:, None, :]
            p_c = w_c / np.maximum(w_c.sum(axis=2, keepdims=True), 1e-15)  # (chunk, n_a, n_g)
            N_c = N_ia[r0:r1]  # (chunk, n_a)

            # Accumulate E and V across n_a=8 strata via fast 2D BLAS DGEMM (chunk, n_g) @ (n_g, n_m)!
            E_c = np.zeros((r1 - r0, n_m), dtype=np.float64)
            V_c = np.zeros((r1 - r0, n_m), dtype=np.float64)
            for a in range(n_a):
                pa = p_c[:, a, :]           # (chunk, n_g)
                na_v = N_c[:, a : a + 1]    # (chunk, 1)
                mu_am = pa @ mu_agm[a]      # (chunk, n_m)
                wm1_am = pa @ wm1_agm[a]
                wm2_am = pa @ wm2_agm[a]
                mw_a = (pa @ mw_ag[a])[:, None]
                var_am = np.maximum(wm2_am - 2.0 * mu_am * wm1_am + (mu_am * mu_am) * mw_a, 0.0)
                E_c += na_v * mu_am
                V_c += na_v * var_am

            V_c = np.maximum(V_c, 1e-12)
            Z_out[r0:r1] = np.where(n_tot_w[r0:r1, None] >= 2.0, (O_c - E_c) / np.sqrt(V_c), 0.0).astype(np.float32)

        return Z_out

    Z_raw = _raw_analytical_z(A)

    z_dec_parts = []
    if leaf_decoy_affinity is not None:
        A_dec = sp.csc_matrix(leaf_decoy_affinity, dtype=np.float32)
        if A_dec.shape[1] > 0:
            z_dec_parts.append(_raw_analytical_z(A_dec))
    n_have = sum(z.shape[1] for z in z_dec_parts)
    if n_have < 16 and n_motifs > 0:
        rng = np.random.default_rng(seed + 8881)
        c2d_indices = [np.flatnonzero(cell_2d == s) for s in range(n_2d)]
        n_rep = max(1, int(np.ceil(float(16 - n_have) / float(n_motifs))))
        A_o_base = A[nz_w, :].tocsc()
        for _ in range(n_rep):
            perm = np.arange(n_o, dtype=np.int32)
            for idx_s in c2d_indices:
                if idx_s.size > 1:
                    perm[idx_s] = rng.permutation(idx_s)
            # Embed permuted open-chromatin rows back into full leaf space cleanly
            A_perm_o = A_o_base[perm, :].tocoo()
            A_perm_full = sp.csc_matrix(
                (A_perm_o.data, (nz_idx[A_perm_o.row], A_perm_o.col)),
                shape=(n_leaves, n_motifs),
                dtype=np.float32,
            )
            z_dec_parts.append(_raw_analytical_z(A_perm_full))

    if z_dec_parts:
        Z_dec = np.hstack(z_dec_parts).astype(np.float64)
        dec_mean = np.mean(Z_dec, axis=1)
        dec_sd = np.std(Z_dec, axis=1)
        dec_mad = np.median(np.abs(Z_dec - np.median(Z_dec, axis=1, keepdims=True)), axis=1) * 1.4826
        kappa_i = np.maximum(1.0, np.minimum(dec_sd, np.maximum(dec_mad, 1.0)))
        Z_cal = (Z_raw.astype(np.float64) - dec_mean[:, None]) / kappa_i[:, None]
    else:
        Z_cal = Z_raw.astype(np.float64)

    return pd.DataFrame(Z_cal.astype(np.float32), index=dataset.barcodes, columns=list(motif_names))


def build_leaf_motif_matrices(
    dataset: ChromatinDataset,
    motifs: Sequence[MotifPWM],
    fasta_path: Optional[str | Path] = None,
    include_decoys: bool = True,
    calibrate_to_genome_gc: bool = True,
    motif_pvalue: float = 5e-4,
    max_sites_per_motif_chrom: Optional[int] = None,
    seed: int = 0,
) -> Tuple[sp.csc_matrix, Optional[sp.csc_matrix], List[str]]:
    """Scan active leaves for DP-quantized genome-GC calibrated PWMs (+ matched shuffled decoys)."""
    fa_path = fasta_path or dataset.fasta_path
    if fa_path is None:
        raise ValueError("build_leaf_motif_matrices requires a reference FASTA path.")
    from ._fasta import open_fasta
    fa = open_fasta(str(fa_path))

    emp_gc = _dataset_empirical_gc(dataset)
    use_emp_gc = calibrate_to_genome_gc and abs(emp_gc - 0.5) > 0.01
    bg_probs = (0.5 * (1.0 - emp_gc), 0.5 * emp_gc, 0.5 * emp_gc, 0.5 * (1.0 - emp_gc)) if use_emp_gc else (0.25, 0.25, 0.25, 0.25)
    motifs_use = recalibrate_motifs_for_gc(motifs, emp_gc if use_emp_gc else 0.5, pvalue=motif_pvalue)

    rng = np.random.default_rng(seed + 1337)
    decoy_motifs = [_make_column_shuffled_decoy(m, rng, bg_probs=bg_probs) for m in motifs_use] if include_decoys else []
    if decoy_motifs and motif_pvalue != 1e-4:
        decoy_motifs = recalibrate_motifs_for_gc(decoy_motifs, emp_gc if use_emp_gc else 0.5, pvalue=motif_pvalue)
    all_motifs = list(motifs_use) + decoy_motifs
    n_real = len(motifs_use)
    n_tot = len(all_motifs)
    n_leaves = dataset.X_leaf.shape[1]

    rows_l, cols_l, vals_l = [], [], []
    for cid, cname in enumerate(dataset.chroms):
        if cname not in fa:
            continue
        l_idx = np.flatnonzero(dataset.leaf_chrom_idx == cid)
        if l_idx.size == 0:
            continue
        clen = int(dataset.chrom_lengths[cname])
        seq_bytes = read_chrom_sequence(fa, cname, clen)
        st = dataset.leaf_start_bp[l_idx]
        en = st + dataset.leaf_width_bp[l_idx]

        hits_map = scan_motifs_in_regions(seq_bytes, st, en, all_motifs, max_sites_per_motif_chrom=max_sites_per_motif_chrom)
        for m_idx, (centers, scores, _) in hits_map.items():
            if centers.size == 0:
                continue
            pos = np.searchsorted(st, centers, side="right") - 1
            valid = (pos >= 0) & (centers < en[np.clip(pos, 0, en.size - 1)])
            if not np.any(valid):
                continue
            leaf_hit = l_idx[pos[valid]]
            m_obj = all_motifs[m_idx]
            w = (scores[valid] - m_obj.threshold) / max(m_obj.max_score - m_obj.threshold, 1e-6) + 0.25
            rows_l.append(leaf_hit.astype(np.int32))
            cols_l.append(np.full(leaf_hit.size, m_idx, dtype=np.int32))
            vals_l.append(w.astype(np.float32))

    if rows_l:
        r_all = np.concatenate(rows_l)
        c_all = np.concatenate(cols_l)
        v_all = np.concatenate(vals_l)
        M_all = sp.coo_matrix((v_all, (r_all, c_all)), shape=(n_leaves, n_tot)).tocsc()
        M_all.data = np.minimum(M_all.data, 3.0)
    else:
        M_all = sp.csc_matrix((n_leaves, n_tot), dtype=np.float32)

    A_real = M_all[:, :n_real].tocsc()
    A_dec = M_all[:, n_real:].tocsc() if include_decoys else None
    names = [m.tf_name for m in motifs_use]
    return A_real, A_dec, names
