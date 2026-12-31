"""Standard single-cell ATAC-seq cell QC metrics (TSS enrichment, FRiP, mito_fraction, nucleosome_signal)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .io import is_mito_chrom


def _merge_intervals(starts: np.ndarray, ends: np.ndarray, chrom_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return strictly sorted, disjoint, clamped [start, end) intervals on [0, chrom_len]."""
    if starts.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    s = np.clip(np.asarray(starts, dtype=np.int64), 0, chrom_len)
    e = np.clip(np.asarray(ends, dtype=np.int64), 0, chrom_len)
    ok = e > s
    if not np.any(ok):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    s, e = s[ok], e[ok]
    order = np.argsort(s, kind="stable")
    s, e = s[order], e[order]
    ms = [int(s[0])]
    me = [int(e[0])]
    for si, ei in zip(s[1:], e[1:]):
        si_i, ei_i = int(si), int(ei)
        if si_i <= me[-1]:
            if ei_i > me[-1]:
                me[-1] = ei_i
        else:
            ms.append(si_i)
            me.append(ei_i)
    return np.asarray(ms, dtype=np.int64), np.asarray(me, dtype=np.int64)


def _points_in_merged(pts: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Boolean mask: True where point p satisfies starts[k] <= p < ends[k] for some merged interval k."""
    if pts.size == 0 or starts.size == 0:
        return np.zeros(pts.size, dtype=bool)
    idx = np.searchsorted(starts, pts, side="right") - 1
    in_b = idx >= 0
    out = np.zeros(pts.size, dtype=bool)
    if np.any(in_b):
        out[in_b] = pts[in_b] < ends[idx[in_b]]
    return out


def _intervals_overlap_merged(
    f_starts: np.ndarray,
    f_ends: np.ndarray,
    m_starts: np.ndarray,
    m_ends: np.ndarray,
) -> np.ndarray:
    """Boolean mask: True where half-open [f_starts[i], f_ends[i]) overlaps any merged [m_starts[k], m_ends[k])."""
    if f_starts.size == 0 or m_starts.size == 0:
        return np.zeros(f_starts.size, dtype=bool)
    # First interval whose end > f_starts[i]
    idx = np.searchsorted(m_ends, f_starts, side="right")
    valid = idx < m_starts.size
    out = np.zeros(f_starts.size, dtype=bool)
    if np.any(valid):
        out[valid] = m_starts[idx[valid]] < f_ends[valid]
    return out


def build_initial_cell_qc(
    barcodes: Sequence[str] | np.ndarray,
    cell_nfrag: np.ndarray,
    *,
    cell_mito_nfrag: Optional[np.ndarray] = None,
    cell_nfr_nfrag: Optional[np.ndarray] = None,
    cell_mono_nfrag: Optional[np.ndarray] = None,
    mito_included_in_nfrag: bool = False,
) -> pd.DataFrame:
    """Build initial cell-level QC DataFrame indexed by cell barcodes."""
    bc_index = pd.Index([str(b) for b in barcodes], name="barcode")
    n_cells = len(bc_index)
    nf = np.asarray(cell_nfrag, dtype=np.float64).ravel()
    if nf.size != n_cells:
        nf = np.zeros(n_cells, dtype=np.float64)

    if cell_mito_nfrag is not None:
        mito = np.asarray(cell_mito_nfrag, dtype=np.float64).ravel()
        denom = nf if mito_included_in_nfrag else (nf + mito)
        mito_frac = np.divide(mito, denom, out=np.zeros(n_cells, dtype=np.float64), where=denom > 0.0)
    else:
        mito = np.full(n_cells, np.nan, dtype=np.float64)
        mito_frac = np.full(n_cells, np.nan, dtype=np.float64)

    if cell_nfr_nfrag is not None and cell_mono_nfrag is not None:
        nfr = np.asarray(cell_nfr_nfrag, dtype=np.float64).ravel()
        mono = np.asarray(cell_mono_nfrag, dtype=np.float64).ravel()
        nuc_sig = np.zeros(n_cells, dtype=np.float64)
        has_both = (nfr > 0.0)
        nuc_sig[has_both] = mono[has_both] / nfr[has_both]
        only_mono = (~has_both) & (mono > 0.0)
        nuc_sig[only_mono] = mono[only_mono]
    else:
        nuc_sig = np.full(n_cells, np.nan, dtype=np.float64)

    return pd.DataFrame(
        {
            "n_frags": nf,
            "n_mito_frags": mito,
            "mito_fraction": mito_frac,
            "nucleosome_signal": nuc_sig,
            "tss_enrichment": np.full(n_cells, np.nan, dtype=np.float64),
            "frip": np.full(n_cells, np.nan, dtype=np.float64),
        },
        index=bc_index,
    )


def compute_cell_qc(
    dataset,
    *,
    tss_df: Optional[pd.DataFrame] = None,
    elements_df: Optional[pd.DataFrame] = None,
    tss_center_bp: int = 50,
    tss_flank_lo_bp: int = 1900,
    tss_flank_hi_bp: int = 2000,
) -> pd.DataFrame:
    """Compute standard scATAC cell QC metrics and store on ``dataset.cell_qc``.

    Computes and returns a DataFrame indexed by ``dataset.barcodes`` with columns:
      - ``n_frags``: total kept nuclear (or ingested) fragments per cell
      - ``n_mito_frags``: mitochondrial fragments per cell (counted even when ``chrM`` is excluded from nuclear tiles)
      - ``mito_fraction``: ``n_mito_frags / (n_nuclear_frags + n_mito_frags)`` in ``[0, 1]``
      - ``nucleosome_signal``: Signac ratio of mononucleosomal (147..294 bp) to NFR (<147 bp) fragments
      - ``tss_enrichment``: depth-unbiased ENCODE/ArchR TSS cut-site enrichment (when ``tss_df`` is provided)
      - ``frip``: fraction of kept fragments overlapping open elements (when ``elements_df`` is provided)
    """
    from .fragments import _release_shard_memmap, read_chrom_shard

    n_cells = int(dataset.X_leaf.shape[0])
    if getattr(dataset, "cell_qc", None) is None or len(dataset.cell_qc) != n_cells:
        mito_in = any(is_mito_chrom(c) for c in dataset.chroms)
        qc = build_initial_cell_qc(
            dataset.barcodes,
            dataset.cell_nfrag,
            mito_included_in_nfrag=mito_in,
        )
    else:
        qc = dataset.cell_qc.copy()
        qc["n_frags"] = np.asarray(dataset.cell_nfrag, dtype=np.float64)

    has_shards = dataset.shard_dir is not None and len(dataset.chroms) > 0
    n_chroms = len(dataset.chroms)
    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}

    # Populate nucleosome_signal from binary shards if missing
    need_nuc = bool(np.all(np.isnan(qc["nucleosome_signal"].to_numpy(dtype=np.float64)))) and has_shards
    # Populate mito_fraction from binary shards if chrM was explicitly included in dataset.chroms and mito is NaN
    mito_cids = {cid for cid, c in enumerate(dataset.chroms) if is_mito_chrom(c)}
    need_mito_from_shards = (
        bool(np.all(np.isnan(qc["mito_fraction"].to_numpy(dtype=np.float64))))
        and has_shards
        and len(mito_cids) > 0
    )

    # Pre-build per-chrom merged TSS center & flank intervals
    tss_center_by_cid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    tss_flank_by_cid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    total_center_bp = 0
    total_flank_bp = 0
    if tss_df is not None and len(tss_df) > 0:
        if not {"chrom", "tss"}.issubset(tss_df.columns):
            raise ValueError("tss_df must contain 'chrom' and 'tss' columns.")
        for ch, grp in tss_df.groupby("chrom", sort=False):
            cid = chr_to_cid.get(str(ch))
            if cid is None:
                continue
            clen = int(dataset.chrom_lengths[str(ch)])
            pos = grp["tss"].to_numpy(dtype=np.int64)
            cs, ce = _merge_intervals(pos - int(tss_center_bp), pos + int(tss_center_bp) + 1, clen)
            fs_raw = np.concatenate([pos - int(tss_flank_hi_bp), pos + int(tss_flank_lo_bp)])
            fe_raw = np.concatenate([pos - int(tss_flank_lo_bp) + 1, pos + int(tss_flank_hi_bp) + 1])
            fs, fe = _merge_intervals(fs_raw, fe_raw, clen)
            if cs.size > 0:
                tss_center_by_cid[cid] = (cs, ce)
                total_center_bp += int(np.sum(ce - cs))
            if fs.size > 0:
                tss_flank_by_cid[cid] = (fs, fe)
                total_flank_bp += int(np.sum(fe - fs))

    # Pre-build per-chrom merged open element intervals for FRiP
    elem_by_cid: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    has_elem_req = elements_df is not None
    if elements_df is not None and len(elements_df) > 0:
        edf = elements_df
        if "significant" in edf.columns:
            edf = edf[edf["significant"].astype(bool)]
        for ch, grp in edf.groupby("chrom", sort=False):
            cid = chr_to_cid.get(str(ch))
            if cid is None:
                continue
            clen = int(dataset.chrom_lengths[str(ch)])
            ms, me = _merge_intervals(
                grp["start"].to_numpy(dtype=np.int64),
                grp["end"].to_numpy(dtype=np.int64),
                clen,
            )
            if ms.size > 0:
                elem_by_cid[cid] = (ms, me)

    need_shard_pass = has_shards and (
        need_nuc or need_mito_from_shards or bool(tss_center_by_cid) or bool(elem_by_cid)
    )

    center_cuts = np.zeros(n_cells, dtype=np.int64)
    flank_cuts = np.zeros(n_cells, dtype=np.int64)
    frip_hits = np.zeros(n_cells, dtype=np.int64)
    nfr_cnt = np.zeros(n_cells, dtype=np.int64)
    mono_cnt = np.zeros(n_cells, dtype=np.int64)
    mito_cnt = np.zeros(n_cells, dtype=np.int64)

    if need_shard_pass:
        for cid in range(n_chroms):
            want_c = (
                need_nuc
                or (need_mito_from_shards and cid in mito_cids)
                or (cid in tss_center_by_cid)
                or (cid in tss_flank_by_cid)
                or (cid in elem_by_cid)
            )
            if not want_c:
                continue
            frags = read_chrom_shard(dataset.shard_dir, cid, n_chroms, memmap=True)
            try:
                n_f = frags.shape[0]
                if n_f == 0:
                    continue
                for f0 in range(0, n_f, 10_000_000):
                    f1 = min(n_f, f0 + 10_000_000)
                    fb = frags[f0:f1]
                    st = fb[:, 0].astype(np.int64)
                    en = fb[:, 1].astype(np.int64)
                    cells = fb[:, 2].astype(np.int64)
                    if need_mito_from_shards and cid in mito_cids:
                        mito_cnt += np.bincount(cells, minlength=n_cells)
                    if need_nuc:
                        flen = en - st
                        nfr_m = (flen > 0) & (flen < 147)
                        mono_m = (flen >= 147) & (flen <= 294)
                        if np.any(nfr_m):
                            nfr_cnt += np.bincount(cells[nfr_m], minlength=n_cells)
                        if np.any(mono_m):
                            mono_cnt += np.bincount(cells[mono_m], minlength=n_cells)
                    if cid in tss_center_by_cid or cid in tss_flank_by_cid:
                        cuts_l = st
                        cuts_r = np.maximum(st, en - 1)
                        if cid in tss_center_by_cid:
                            cs, ce = tss_center_by_cid[cid]
                            ml = _points_in_merged(cuts_l, cs, ce)
                            mr = _points_in_merged(cuts_r, cs, ce)
                            if np.any(ml):
                                center_cuts += np.bincount(cells[ml], minlength=n_cells)
                            if np.any(mr):
                                center_cuts += np.bincount(cells[mr], minlength=n_cells)
                        if cid in tss_flank_by_cid:
                            fs, fe = tss_flank_by_cid[cid]
                            ml = _points_in_merged(cuts_l, fs, fe)
                            mr = _points_in_merged(cuts_r, fs, fe)
                            if np.any(ml):
                                flank_cuts += np.bincount(cells[ml], minlength=n_cells)
                            if np.any(mr):
                                flank_cuts += np.bincount(cells[mr], minlength=n_cells)
                    if cid in elem_by_cid:
                        ms, me = elem_by_cid[cid]
                        hit = _intervals_overlap_merged(st, en, ms, me)
                        if np.any(hit):
                            frip_hits += np.bincount(cells[hit], minlength=n_cells)
            finally:
                _release_shard_memmap(frags)

    if need_nuc:
        nfr_f = nfr_cnt.astype(np.float64)
        mono_f = mono_cnt.astype(np.float64)
        nuc_sig = np.zeros(n_cells, dtype=np.float64)
        has_nfr = nfr_f > 0.0
        nuc_sig[has_nfr] = mono_f[has_nfr] / nfr_f[has_nfr]
        only_m = (~has_nfr) & (mono_f > 0.0)
        nuc_sig[only_m] = mono_f[only_m]
        qc["nucleosome_signal"] = nuc_sig

    if need_mito_from_shards:
        nf_arr = np.asarray(dataset.cell_nfrag, dtype=np.float64)
        mf_arr = mito_cnt.astype(np.float64)
        qc["n_mito_frags"] = mf_arr
        qc["mito_fraction"] = np.divide(mf_arr, nf_arr, out=np.zeros(n_cells, dtype=np.float64), where=nf_arr > 0.0)

    # Tile-matrix fallback for FRiP and TSS enrichment when shard_dir is None (e.g. from_anndata)
    if not has_shards and (bool(elem_by_cid) or bool(tss_center_by_cid)):
        leaf_cid = np.asarray(dataset.leaf_chrom_idx, dtype=np.int64)
        leaf_st = np.asarray(dataset.leaf_start_bp, dtype=np.int64)
        leaf_en = leaf_st + np.asarray(dataset.leaf_width_bp, dtype=np.int64)
        X_mat = dataset.X_leaf
        if bool(elem_by_cid):
            in_el = np.zeros(leaf_cid.size, dtype=bool)
            for cid, (ms, me) in elem_by_cid.items():
                idx_c = np.flatnonzero(leaf_cid == cid)
                if idx_c.size > 0:
                    in_el[idx_c] = _intervals_overlap_merged(leaf_st[idx_c], leaf_en[idx_c], ms, me)
            if np.any(in_el):
                w = in_el.astype(np.float32)
                frip_hits = np.asarray(X_mat @ w).ravel().astype(np.int64)
        if bool(tss_center_by_cid):
            in_c = np.zeros(leaf_cid.size, dtype=bool)
            in_f = np.zeros(leaf_cid.size, dtype=bool)
            for cid, (cs, ce) in tss_center_by_cid.items():
                idx_c = np.flatnonzero(leaf_cid == cid)
                if idx_c.size > 0:
                    in_c[idx_c] = _intervals_overlap_merged(leaf_st[idx_c], leaf_en[idx_c], cs, ce)
            for cid, (fs, fe) in tss_flank_by_cid.items():
                idx_c = np.flatnonzero(leaf_cid == cid)
                if idx_c.size > 0:
                    in_f[idx_c] = _intervals_overlap_merged(leaf_st[idx_c], leaf_en[idx_c], fs, fe)
            if np.any(in_c):
                center_cuts = (2.0 * np.asarray(X_mat @ in_c.astype(np.float32)).ravel()).astype(np.int64)
            if np.any(in_f):
                flank_cuts = (2.0 * np.asarray(X_mat @ in_f.astype(np.float32)).ravel()).astype(np.int64)

    # Compute exact depth-unbiased TSS enrichment:
    # bg_rate = (flank_cuts + 1) / (flank_bp + 1 / r_genome), where r_genome = 2*n_frags / genome_bp.
    # Under a uniform null at ANY sequencing depth, E[bg_rate] == r_genome == E[center_rate] => TSS enrichment == 1.0!
    if tss_df is not None:
        nf_arr = np.asarray(dataset.cell_nfrag, dtype=np.float64)
        genome_bp = float(sum(int(dataset.chrom_lengths[c]) for c in dataset.chroms if not is_mito_chrom(c)))
        if genome_bp <= 0.0:
            genome_bp = float(sum(int(v) for v in dataset.chrom_lengths.values()))
        if total_center_bp > 0 and genome_bp > 0.0:
            tss_enr = np.zeros(n_cells, dtype=np.float64)
            pos_cells = nf_arr > 0.0
            if np.any(pos_cells):
                r_genome = (2.0 * nf_arr[pos_cells]) / genome_bp
                c_rate = center_cuts[pos_cells].astype(np.float64) / float(total_center_bp)
                bg_rate = (flank_cuts[pos_cells].astype(np.float64) + 1.0) / (
                    float(total_flank_bp) + 1.0 / np.maximum(r_genome, 1e-12)
                )
                tss_enr[pos_cells] = c_rate / np.maximum(bg_rate, 1e-12)
            qc["tss_enrichment"] = tss_enr
        else:
            qc["tss_enrichment"] = np.zeros(n_cells, dtype=np.float64)

    if has_elem_req:
        nf_arr = np.asarray(dataset.cell_nfrag, dtype=np.float64)
        qc["frip"] = np.divide(
            frip_hits.astype(np.float64),
            nf_arr,
            out=np.zeros(n_cells, dtype=np.float64),
            where=nf_arr > 0.0,
        )

    dataset.cell_qc = qc
    return qc
