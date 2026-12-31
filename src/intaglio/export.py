"""Standard genomics output exporters (ENCODE narrowPeak, TOBIAS BED, bedGraph/bigWig, BEDPE/interact/Cicero, AnnData/MuData)."""
from __future__ import annotations

import gzip
import math
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm

from .fragments import ChromatinDataset, _release_shard_memmap, read_chrom_sequence, read_chrom_shard
from .store import CompactChromatinStore
from .tn5_bias import Tn5BiasModel

PathLike = Union[str, Path]


class _StdoutTextWrapper:
    def __init__(self):
        import sys as _sys
        self._out = _sys.stdout
    def write(self, s: str) -> int:
        return self._out.write(s)
    def flush(self) -> None:
        self._out.flush()
    def __enter__(self):
        return self
    def __exit__(self, *args) -> None:
        self._out.flush()


def _open_text_out(path: PathLike):
    if str(path) == "-":
        return _StdoutTextWrapper()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if str(p).lower().endswith(".gz"):
        return gzip.open(p, "wt", encoding="utf-8", compresslevel=3)
    return open(p, "w", encoding="utf-8")


def _chrom_sort_key(chrom: str, chrom_order_map: Optional[Dict[str, int]] = None) -> Tuple[int, str]:
    if chrom_order_map is not None and chrom in chrom_order_map:
        return (chrom_order_map[chrom], chrom)
    return (1_000_000_000, chrom)


# ============================================================================
# 1. ENCODE 10-column narrowPeak (BED6+4) exporter
# ============================================================================
def export_narrowpeak(
    elements_df: pd.DataFrame,
    path: PathLike,
    *,
    only_significant: bool = True,
    name_prefix: str = "intaglio_element",
    chrom_order: Optional[Sequence[str]] = None,
) -> Path:
    """Export accessible elements in standard ENCODE 10-column narrowPeak (BED6+4) format.

    Columns (tab-separated, no header, coordinate-sorted):
      1. chrom
      2. chromStart (0-based)
      3. chromEnd (0-based, half-open)
      4. name
      5. score (integer in [0, 1000], min(1000, round(-10 * log10(qvalue))))
      6. strand ('.')
      7. signalValue (fold enrichment)
      8. pValue (-log10 one-sided p-value)
      9. qValue (-log10 BH q-value)
     10. peak (0-based summit offset from chromStart)
    """
    out_p = Path(path)
    df = elements_df
    if only_significant and "significant" in df.columns:
        df = df[df["significant"].astype(bool)]

    order_map = {str(c): i for i, c in enumerate(chrom_order)} if chrom_order is not None else None
    rows: List[Tuple[Tuple[int, str], int, int, str, float, float, float, int]] = []
    ln10 = math.log(10.0)

    if len(df) > 0:
        has_fe = "fold_enrichment" in df.columns
        has_z = "z_glr" in df.columns
        has_sc = "score" in df.columns
        has_q = "qvalue" in df.columns
        has_summit = "summit_offset" in df.columns

        for row in df.itertuples(index=False):
            ch = str(row.chrom)
            s = max(0, int(row.start))
            e = max(s + 1, int(row.end))
            fe = float(getattr(row, "fold_enrichment", 1.0)) if has_fe else 1.0
            if not math.isfinite(fe) or fe < 0.0:
                fe = 0.0
            z_val = float(getattr(row, "score", getattr(row, "z_glr", 0.0))) if (has_sc or has_z) else 0.0
            if math.isfinite(z_val):
                neg_log10_p = min(300.0, max(0.0, float(-norm.logsf(z_val) / ln10)))
            else:
                neg_log10_p = 0.0
            if has_q:
                qv = float(row.qvalue)
                if not math.isfinite(qv):
                    neg_log10_q = 0.0
                else:
                    neg_log10_q = max(0.0, -math.log10(max(qv, 1e-300)))
            else:
                neg_log10_q = neg_log10_p
            pk = int(getattr(row, "summit_offset", (e - s) // 2)) if has_summit else ((e - s) // 2)
            pk = max(0, min(e - s - 1, pk))
            rows.append((_chrom_sort_key(ch, order_map), s, e, ch, fe, neg_log10_p, neg_log10_q, pk))

    rows.sort(key=lambda r: (r[0], r[1], r[2]))

    with _open_text_out(out_p) as fh:
        for idx, (_, s, e, ch, fe, nlp, nlq, pk) in enumerate(rows, start=1):
            bed_score = int(max(0, min(1000, round(10.0 * nlq))))
            fh.write(f"{ch}\t{s}\t{e}\t{name_prefix}_{idx}\t{bed_score}\t.\t{fe:.4f}\t{nlp:.4f}\t{nlq:.4f}\t{pk}\n")
    return out_p


# ============================================================================
# 2. TOBIAS-compatible *_bound.bed / *_unbound.bed footprint exporter
# ============================================================================
def export_footprint_beds(
    sites_df: pd.DataFrame,
    out_dir: PathLike,
    *,
    motif_widths: Optional[Mapping[str, int]] = None,
    alpha: float = 0.05,
    p_bind_threshold: Optional[float] = None,
    chrom_order: Optional[Sequence[str]] = None,
) -> Dict[str, Tuple[Path, Path]]:
    """Write TOBIAS BINDetect-compatible 6-column `{motif_id}_bound.bed` and `{motif_id}_unbound.bed` files."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    order_map = {str(c): i for i, c in enumerate(chrom_order)} if chrom_order is not None else None
    written: Dict[str, Tuple[Path, Path]] = {}

    if len(sites_df) == 0:
        return written

    has_strand = "strand" in sites_df.columns
    has_sig = "fp_significant" in sites_df.columns
    has_q = "fp_qvalue" in sites_df.columns
    has_pb = "p_bind" in sites_df.columns

    for mid, sub in sites_df.groupby("motif_id", sort=False):
        mid_s = str(mid)
        safe_id = mid_s.replace("/", "_").replace(" ", "_")
        w = int(motif_widths[mid_s]) if (motif_widths is not None and mid_s in motif_widths) else 10
        hw = max(1, w // 2)
        rw = max(1, w - hw)

        bound_rows: List[Tuple[Tuple[int, str], int, int, str, str, int, str]] = []
        unbound_rows: List[Tuple[Tuple[int, str], int, int, str, str, int, str]] = []

        for row in sub.itertuples(index=False):
            ch = str(row.chrom)
            ctr = int(row.center)
            s = max(0, ctr - hw)
            e = max(s + 1, ctr + rw)
            tf = str(getattr(row, "tf_name", mid_s))
            pb = float(getattr(row, "p_bind", 0.0)) if has_pb else 0.0
            if not math.isfinite(pb):
                pb = 0.0
            sc = int(max(0, min(1000, round(1000.0 * pb))))
            if has_strand:
                st_raw = getattr(row, "strand", ".")
                st = "+" if st_raw in (1, "+") else ("-" if st_raw in (-1, "-") else ".")
            else:
                st = "."
            if p_bind_threshold is not None:
                is_bound = pb >= float(p_bind_threshold)
            elif has_sig:
                is_bound = bool(row.fp_significant)
            elif has_q:
                is_bound = float(row.fp_qvalue) <= alpha
            else:
                is_bound = pb >= 0.5
            rec = (_chrom_sort_key(ch, order_map), s, e, ch, f"{tf}_{mid_s}", sc, st)
            if is_bound:
                bound_rows.append(rec)
            else:
                unbound_rows.append(rec)

        bound_rows.sort(key=lambda r: (r[0], r[1], r[2]))
        unbound_rows.sort(key=lambda r: (r[0], r[1], r[2]))

        p_b = od / f"{safe_id}_bound.bed"
        p_u = od / f"{safe_id}_unbound.bed"
        with open(p_b, "w", encoding="utf-8") as fh:
            for _, s, e, ch, nm, sc, st in bound_rows:
                fh.write(f"{ch}\t{s}\t{e}\t{nm}\t{sc}\t{st}\n")
        with open(p_u, "w", encoding="utf-8") as fh:
            for _, s, e, ch, nm, sc, st in unbound_rows:
                fh.write(f"{ch}\t{s}\t{e}\t{nm}\t{sc}\t{st}\n")
        written[mid_s] = (p_b, p_u)

    return written


# ============================================================================
# 3. bedGraph & zero-dependency UCSC bigWig v4 writer + Tn5 track exporter
# ============================================================================
def _rle_bedgraph_intervals(
    starts: np.ndarray,
    ends: np.ndarray,
    vals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length merge contiguous intervals sharing identical float32 values."""
    if starts.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    st = np.asarray(starts, dtype=np.int64)
    en = np.asarray(ends, dtype=np.int64)
    vl = np.asarray(vals, dtype=np.float32)
    keep = np.isfinite(vl) & (en > st)
    if not np.any(keep):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    st, en, vl = st[keep], en[keep], vl[keep]
    if st.size > 1 and (np.any(st[1:] < st[:-1]) or np.any((st[1:] == st[:-1]) & (en[1:] < en[:-1]))):
        ord_i = np.lexsort((en, st))
        st, en, vl = st[ord_i], en[ord_i], vl[ord_i]
    if st.size > 1 and np.any(st[1:] < en[:-1]):
        raise ValueError("Overlapping intervals are not valid in UCSC bedGraph/bigWig tracks.")
    # Merge adjacent intervals with equal start==prev_end and equal float32 value
    if st.size == 1:
        return st, en, vl
    same = (st[1:] == en[:-1]) & (vl[1:] == vl[:-1])
    if not np.any(same):
        return st, en, vl
    edges = np.flatnonzero(~same) + 1
    run_starts = np.concatenate([[0], edges])
    run_ends = np.concatenate([edges - 1, [st.size - 1]])
    return st[run_starts], en[run_ends], vl[run_starts]


def export_bedgraph(
    intervals_by_chrom: Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    path: PathLike,
    *,
    track_name: Optional[str] = None,
    chrom_order: Optional[Sequence[str]] = None,
) -> Path:
    """Write strictly sorted, non-overlapping, run-length merged UCSC bedGraph (`.bedGraph` or `.bedGraph.gz`)."""
    out_p = Path(path)
    chroms = list(chrom_order) if chrom_order is not None else sorted(intervals_by_chrom.keys())
    with _open_text_out(out_p) as fh:
        if track_name:
            fh.write(f'track type=bedGraph name="{track_name}"\n')
        for ch in chroms:
            if ch not in intervals_by_chrom:
                continue
            st, en, vl = _rle_bedgraph_intervals(*intervals_by_chrom[ch])
            for s, e, v in zip(st, en, vl):
                fh.write(f"{ch}\t{int(s)}\t{int(e)}\t{float(v):.6g}\n")
    return out_p


def _write_bigwig_pure_python(
    intervals_by_chrom: Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    chrom_lengths: Mapping[str, int],
    path: PathLike,
    *,
    section_items: int = 1024,
) -> Path:
    """Zero-dependency UCSC bigWig v4 binary writer (readable by pyBigWig, IGV, UCSC, deeptools)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # B+ tree requires lexicographic sort on chrom name bytes
    chrom_list = sorted((str(c), int(L)) for c, L in chrom_lengths.items() if int(L) > 0)
    if not chrom_list:
        raise ValueError("chrom_lengths must contain at least one chromosome with length > 0.")
    chrom_id_map = {c: i for i, (c, _) in enumerate(chrom_list)}

    # Prepare bedGraph data sections (each <= section_items intervals, zlib-compressed)
    # Track total summary stats accurately
    bases_covered = 0
    min_val = math.inf
    max_val = -math.inf
    sum_data = 0.0
    sum_squares = 0.0
    max_uncomp_size = 0

    # Each section tuple: (chrom_id, sec_start, sec_end, compressed_bytes)
    sections: List[Tuple[int, int, int, bytes]] = []
    for cid, (ch, clen) in enumerate(chrom_list):
        if ch not in intervals_by_chrom:
            continue
        st, en, vl = _rle_bedgraph_intervals(*intervals_by_chrom[ch])
        if st.size == 0:
            continue
        # Clamp strictly to [0, clen]
        st = np.clip(st, 0, clen)
        en = np.clip(en, 0, clen)
        ok = en > st
        st, en, vl = st[ok], en[ok], vl[ok]
        if st.size == 0:
            continue
        # Ensure strict sort
        if st.size > 1 and np.any(st[1:] < st[:-1]):
            ord_i = np.argsort(st, kind="stable")
            st, en, vl = st[ord_i], en[ord_i], vl[ord_i]
        widths = (en - st).astype(np.float64)
        vf64 = vl.astype(np.float64)
        bases_covered += int(np.sum(en - st))
        min_val = min(min_val, float(np.min(vf64)))
        max_val = max(max_val, float(np.max(vf64)))
        sum_data += float(np.sum(widths * vf64))
        sum_squares += float(np.sum(widths * vf64 * vf64))

        for off in range(0, st.size, section_items):
            s_sl = st[off : off + section_items]
            e_sl = en[off : off + section_items]
            v_sl = vl[off : off + section_items]
            cnt = int(s_sl.size)
            sec_s = int(s_sl[0])
            sec_e = int(e_sl[-1])
            buf = bytearray(24 + 12 * cnt)
            struct.pack_into("<IIIIIBBH", buf, 0, cid, sec_s, sec_e, 0, 0, 1, 0, cnt)
            pos = 24
            for si, ei, vi in zip(s_sl, e_sl, v_sl):
                struct.pack_into("<IIf", buf, pos, int(si), int(ei), float(vi))
                pos += 12
            if len(buf) > max_uncomp_size:
                max_uncomp_size = len(buf)
            comp = zlib.compress(bytes(buf), level=6)
            sections.append((cid, sec_s, sec_e, comp))

    if bases_covered == 0:
        min_val, max_val = 0.0, 0.0

    # Layout:
    #   [0..64)      Common header (64 B)
    #   [64..104)    Total summary (40 B)
    #   [104..ct_end) B+ tree chromosome index
    #   [fd_off..fd_end) u64 dataCount + compressed sections
    #   [fi_off..eof) R-tree spatial index
    total_summary_offset = 64
    chrom_tree_offset = 104

    # Build B+ tree bytes (supports arbitrary chrom counts cleanly via multi-level if > 256)
    key_size = max(len(c.encode("utf-8")) for c, _ in chrom_list)
    bpt_block_size = min(max(len(chrom_list), 1), 256)
    bpt_hdr = struct.pack(
        "<IIIIQQ",
        0x78CA8C91,
        bpt_block_size,
        key_size,
        8,
        len(chrom_list),
        0,
    )
    # Build leaf nodes of <= bpt_block_size entries
    leaf_nodes: List[Tuple[bytes, bytes]] = []  # (first_key_padded, node_bytes)
    for i0 in range(0, len(chrom_list), bpt_block_size):
        chunk = chrom_list[i0 : i0 + bpt_block_size]
        nb = bytearray()
        nb += struct.pack("<BBH", 1, 0, len(chunk))
        first_k = b""
        for idx_in, (cname, clen) in enumerate(chunk):
            kb = cname.encode("utf-8").ljust(key_size, b"\x00")
            if idx_in == 0:
                first_k = kb
            nb += kb + struct.pack("<II", chrom_id_map[cname], clen)
        leaf_nodes.append((first_k, bytes(nb)))

    # Assemble B+ tree levels bottom-up so root sits right at chrom_tree_offset + 32
    def _pack_bpt(nodes: List[Tuple[bytes, bytes]], base_off: int) -> bytes:
        if len(nodes) == 1:
            return nodes[0][1]
        # Multi-level internal nodes pointing to child file offsets
        levels: List[List[Tuple[bytes, List[int]]]] = []
        # Simple 2+ level packing: build child sizes from bottom up? Even cleaner: compute sizes recursively
        # First group into parent buckets of size bpt_block_size
        cur_level_bytes = [n[1] for n in nodes]
        cur_level_keys = [n[0] for n in nodes]
        tree_levels: List[Tuple[List[bytes], List[List[int]]]] = []
        # Represent each non-leaf level as list of (keys_per_node, child_indices)
        n_cur = len(nodes)
        parent_groups: List[List[List[int]]] = []
        while n_cur > 1:
            groups = [list(range(j, min(j + bpt_block_size, n_cur))) for j in range(0, n_cur, bpt_block_size)]
            parent_groups.append(groups)
            n_cur = len(groups)
        # Assign offsets top-down: root first, then intermediate levels, then leaves
        level_offs: List[List[int]] = []
        off_cur = base_off
        for groups in reversed(parent_groups):
            offs = []
            for g in groups:
                offs.append(off_cur)
                off_cur += 4 + len(g) * (key_size + 8)
            level_offs.append(offs)
        leaf_offs = []
        for b in cur_level_bytes:
            leaf_offs.append(off_cur)
            off_cur += len(b)
        level_offs.append(leaf_offs)

        # Compute first-key per node bottom-up
        keys_by_level: List[List[bytes]] = [cur_level_keys]
        for groups in parent_groups:
            prev_k = keys_by_level[-1]
            keys_by_level.append([prev_k[g[0]] for g in groups])
        keys_top_down = list(reversed(keys_by_level))

        out = bytearray()
        rev_groups = list(reversed(parent_groups))
        for li, groups in enumerate(rev_groups):
            child_offs = level_offs[li + 1]
            child_keys = keys_top_down[li + 1]
            for g in groups:
                out += struct.pack("<BBH", 0, 0, len(g))
                for ci in g:
                    out += child_keys[ci] + struct.pack("<Q", child_offs[ci])
        for b in cur_level_bytes:
            out += b
        return bytes(out)

    bpt_body = _pack_bpt(leaf_nodes, chrom_tree_offset + 32)
    bpt_bytes = bpt_hdr + bpt_body

    full_data_offset = chrom_tree_offset + len(bpt_bytes)
    # Record exact file offset & compressed size of each data section
    sec_pos = full_data_offset + 8  # after u64 dataCount
    # R-tree leaf item: (startChrom, startBase, endChrom, endBase, dataOffset, dataSize)
    rt_items: List[Tuple[int, int, int, int, int, int]] = []
    for cid, sec_s, sec_e, comp in sections:
        rt_items.append((cid, sec_s, cid, sec_e, sec_pos, len(comp)))
        sec_pos += len(comp)

    full_index_offset = sec_pos

    # Build R-tree spatial index (48-byte header + tree nodes)
    rt_block_size = 256
    if rt_items:
        s_chr, s_base = rt_items[0][0], rt_items[0][1]
        e_chr, e_base = rt_items[-1][2], rt_items[-1][3]
    else:
        s_chr, s_base, e_chr, e_base = 0, 0, 0, 0
    rt_hdr = struct.pack(
        "<IIQIIIIQII",
        0x2468ACE0,
        rt_block_size,
        len(rt_items),
        s_chr,
        s_base,
        e_chr,
        e_base,
        full_index_offset,
        1,
        0,
    )

    def _pack_rtree(items: List[Tuple[int, int, int, int, int, int]], base_off: int) -> bytes:
        if not items:
            return struct.pack("<BBH", 1, 0, 0)
        # Leaf nodes
        leaf_bytes: List[bytes] = []
        leaf_bounds: List[Tuple[int, int, int, int]] = []
        for i0 in range(0, len(items), rt_block_size):
            chunk = items[i0 : i0 + rt_block_size]
            nb = bytearray()
            nb += struct.pack("<BBH", 1, 0, len(chunk))
            for sc, sb, ec, eb, doff, dsz in chunk:
                nb += struct.pack("<IIIIQQ", sc, sb, ec, eb, doff, dsz)
            leaf_bytes.append(bytes(nb))
            leaf_bounds.append((chunk[0][0], chunk[0][1], chunk[-1][2], chunk[-1][3]))
        if len(leaf_bytes) == 1:
            return leaf_bytes[0]
        parent_groups: List[List[List[int]]] = []
        n_cur = len(leaf_bytes)
        while n_cur > 1:
            groups = [list(range(j, min(j + rt_block_size, n_cur))) for j in range(0, n_cur, rt_block_size)]
            parent_groups.append(groups)
            n_cur = len(groups)
        level_offs: List[List[int]] = []
        off_cur = base_off
        for groups in reversed(parent_groups):
            offs = []
            for g in groups:
                offs.append(off_cur)
                off_cur += 4 + len(g) * 24
            level_offs.append(offs)
        l_offs = []
        for b in leaf_bytes:
            l_offs.append(off_cur)
            off_cur += len(b)
        level_offs.append(l_offs)

        bounds_by_level: List[List[Tuple[int, int, int, int]]] = [leaf_bounds]
        for groups in parent_groups:
            prev_b = bounds_by_level[-1]
            bounds_by_level.append([
                (prev_b[g[0]][0], prev_b[g[0]][1], prev_b[g[-1]][2], prev_b[g[-1]][3])
                for g in groups
            ])
        bounds_top = list(reversed(bounds_by_level))
        out = bytearray()
        for li, groups in enumerate(reversed(parent_groups)):
            child_offs = level_offs[li + 1]
            child_bounds = bounds_top[li + 1]
            for g in groups:
                out += struct.pack("<BBH", 0, 0, len(g))
                for ci in g:
                    sc, sb, ec, eb = child_bounds[ci]
                    out += struct.pack("<IIIIQ", sc, sb, ec, eb, child_offs[ci])
        for b in leaf_bytes:
            out += b
        return bytes(out)

    rt_bytes = rt_hdr + _pack_rtree(rt_items, full_index_offset + 48)

    common_hdr = struct.pack(
        "<IHHQQQHHQQIQ",
        0x888FFC26,
        4,
        0,  # zoomLevels = 0
        chrom_tree_offset,
        full_data_offset,
        full_index_offset,
        0,
        0,
        0,
        total_summary_offset,
        max_uncomp_size,
        0,
    )
    summary_bytes = struct.pack("<Qdddd", bases_covered, min_val, max_val, sum_data, sum_squares)

    with open(out_p, "wb") as fh:
        fh.write(common_hdr)
        fh.write(summary_bytes)
        fh.write(bpt_bytes)
        fh.write(struct.pack("<Q", len(sections)))
        for _, _, _, comp in sections:
            fh.write(comp)
        fh.write(rt_bytes)
    return out_p


def export_bigwig(
    intervals_by_chrom: Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    chrom_lengths: Mapping[str, int],
    path: PathLike,
) -> Path:
    """Export sorted non-overlapping intervals to a standard UCSC bigWig (`.bw`) file."""
    for cname, clen in chrom_lengths.items():
        if int(clen) < 0 or int(clen) > 0xFFFFFFFF:
            raise ValueError(
                f"Chromosome {cname!r} length {int(clen)} exceeds UCSC bigWig v4 uint32 limit (4,294,967,295 bp); use bedGraph for >4.29 Gb chromosomes."
            )
    return _write_bigwig_pure_python(intervals_by_chrom, chrom_lengths, path)


def export_tn5_tracks(
    dataset: ChromatinDataset,
    tn5_model: Tn5BiasModel,
    out_prefix: PathLike,
    *,
    chroms: Optional[Sequence[str]] = None,
    cell_mask: Optional[np.ndarray] = None,
    bin_bp: int = 1,
    smooth_bp: int = 50,
    write_bigwig: bool = True,
    sites_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    """Export TOBIAS-style Tn5-bias-corrected, uncorrected, expected, and footprint-score tracks as bedGraph & bigWig.

    Computes per-base (or ``bin_bp``-binned) observed Tn5 cut counts ``obs(x)``, leave-one-chromosome-out
    expected cleavage ``exp(x)`` from ``tn5_model``, and bias-corrected signal ``obs(x) - exp(x)`` over all
    covered spans, writing sorted non-overlapping bedGraph (and optional UCSC bigWig ``.bw``) files.
    """
    if dataset.shard_dir is None:
        raise ValueError("export_tn5_tracks() requires binary fragment shards (from ingest_fragments/from_bam/from_fastqs).")
    if dataset.fasta_path is None:
        raise ValueError("export_tn5_tracks() requires dataset.fasta_path for Tn5 sequence propensity scoring.")

    from ._fasta import open_fasta
    from scipy.ndimage import uniform_filter1d

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    target_chroms = list(chroms) if chroms is not None else list(dataset.chroms)
    chr_to_cid = {c: i for i, c in enumerate(dataset.chroms)}
    mask = np.asarray(cell_mask, dtype=bool).ravel() if cell_mask is not None else None
    step = max(1, int(bin_bp))
    win = max(5, int(smooth_bp))

    uncorr_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    exp_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    corr_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    chrom_lens_out: Dict[str, int] = {}

    with open_fasta(str(dataset.fasta_path), sequence_always_upper=False) as fa:
        for cname in target_chroms:
            cid = chr_to_cid.get(cname)
            if cid is None or cname not in fa:
                continue
            clen = int(dataset.chrom_lengths[cname])
            chrom_lens_out[cname] = clen
            frags_mm = read_chrom_shard(dataset.shard_dir, cid, len(dataset.chroms), memmap=True)
            try:
                if frags_mm.shape[0] == 0:
                    continue
                cdtype = np.int64 if frags_mm.dtype == np.int64 else np.int32
                if mask is not None:
                    sel = mask[frags_mm[:, 2]]
                    if not np.any(sel):
                        continue
                    frags_u = np.array(frags_mm[sel], dtype=cdtype, order="C", copy=True)
                else:
                    frags_u = np.array(frags_mm, dtype=cdtype, order="C", copy=True)
            finally:
                _release_shard_memmap(frags_mm)
            from .footprinting import _dedup_frags_96bit
            from ._native import get_native_lib
            frags_u = _dedup_frags_96bit(frags_u, get_native_lib())
            st = frags_u[:, 0].astype(np.int64)
            en = frags_u[:, 1].astype(np.int64)

            c_l = np.clip(st + int(tn5_model.shift_L), 0, clen - 1)
            c_r = np.clip(en + int(tn5_model.shift_R), 0, clen - 1)
            cuts = np.concatenate([c_l, c_r])
            if cuts.size == 0:
                continue
            cuts.sort()

            # Build merged covered spans +-win around cuts so memory stays tiny on sparse chromosomes
            span_s_raw = np.maximum(0, cuts - win)
            span_e_raw = np.minimum(clen, cuts + win + 1)
            ms_list = [int(span_s_raw[0])]
            me_list = [int(span_e_raw[0])]
            for s_i, e_i in zip(span_s_raw[1:], span_e_raw[1:]):
                si, ei = int(s_i), int(e_i)
                if si <= me_list[-1]:
                    if ei > me_list[-1]:
                        me_list[-1] = ei
                else:
                    ms_list.append(si)
                    me_list.append(ei)
            ms = np.asarray(ms_list, dtype=np.int64)
            me = np.asarray(me_list, dtype=np.int64)

            seq_bytes = read_chrom_sequence(fa, cname, clen)
            b_track = tn5_model.score_chrom_track(seq_bytes, ms, me, holdout_chrom=cname)

            u_st, u_en, u_vl = [], [], []
            e_st, e_en, e_vl = [], [], []
            c_st, c_en, c_vl = [], [], []

            for s0, e0 in zip(ms, me):
                L = int(e0 - s0)
                if L <= 0:
                    continue
                i0 = int(np.searchsorted(cuts, s0, side="left"))
                i1 = int(np.searchsorted(cuts, e0, side="left"))
                obs = np.bincount(cuts[i0:i1] - s0, minlength=L).astype(np.float64)
                b_loc = np.maximum(b_track[s0:e0].astype(np.float64), 1e-6)
                k_w = min(L, 2 * win + 1)
                obs_sm = uniform_filter1d(obs, size=k_w, mode="nearest")
                b_sm = np.maximum(uniform_filter1d(b_loc, size=k_w, mode="nearest"), 1e-6)
                exp = obs_sm * (b_loc / b_sm)
                corr = obs - exp

                if step == 1:
                    nz = (obs != 0.0) | (np.abs(corr) >= 1e-4)
                    idx_nz = np.flatnonzero(nz)
                    if idx_nz.size == 0:
                        continue
                    pos_s = s0 + idx_nz
                    pos_e = pos_s + 1
                    u_st.append(pos_s); u_en.append(pos_e); u_vl.append(obs[idx_nz].astype(np.float32))
                    e_st.append(pos_s); e_en.append(pos_e); e_vl.append(exp[idx_nz].astype(np.float32))
                    c_st.append(pos_s); c_en.append(pos_e); c_vl.append(corr[idx_nz].astype(np.float32))
                else:
                    n_b = (L + step - 1) // step
                    pad = n_b * step - L
                    if pad > 0:
                        obs_p = np.pad(obs, (0, pad))
                        exp_p = np.pad(exp, (0, pad))
                        corr_p = np.pad(corr, (0, pad))
                    else:
                        obs_p, exp_p, corr_p = obs, exp, corr
                    ob_b = obs_p.reshape(n_b, step).sum(axis=1)
                    ex_b = exp_p.reshape(n_b, step).sum(axis=1)
                    co_b = corr_p.reshape(n_b, step).sum(axis=1)
                    bs = s0 + np.arange(n_b, dtype=np.int64) * step
                    be = np.minimum(e0, bs + step)
                    nz = (ob_b != 0.0) | (np.abs(co_b) >= 1e-4)
                    if not np.any(nz):
                        continue
                    u_st.append(bs[nz]); u_en.append(be[nz]); u_vl.append(ob_b[nz].astype(np.float32))
                    e_st.append(bs[nz]); e_en.append(be[nz]); e_vl.append(ex_b[nz].astype(np.float32))
                    c_st.append(bs[nz]); c_en.append(be[nz]); c_vl.append(co_b[nz].astype(np.float32))

            if c_st:
                uncorr_map[cname] = (np.concatenate(u_st), np.concatenate(u_en), np.concatenate(u_vl))
                exp_map[cname] = (np.concatenate(e_st), np.concatenate(e_en), np.concatenate(e_vl))
                corr_map[cname] = (np.concatenate(c_st), np.concatenate(c_en), np.concatenate(c_vl))

    out_files: Dict[str, str] = {}
    for key, mp in [("corrected", corr_map), ("uncorrected", uncorr_map), ("expected", exp_map)]:
        bg_p = Path(f"{prefix}_{key}.bedGraph")
        export_bedgraph(mp, bg_p, chrom_order=target_chroms)
        out_files[f"{key}_bedgraph"] = str(bg_p)
        if write_bigwig and chrom_lens_out:
            bw_p = Path(f"{prefix}_{key}.bw")
            export_bigwig(mp, chrom_lens_out, bw_p)
            out_files[f"{key}_bigwig"] = str(bw_p)

    # Optional motif footprint score track (max p_bind per site window)
    if sites_df is not None and len(sites_df) > 0:
        fp_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for ch, grp in sites_df.groupby("chrom", sort=False):
            ch_s = str(ch)
            clen = int(chrom_lens_out.get(ch_s, dataset.chrom_lengths.get(ch_s, 0)))
            if clen <= 0:
                continue
            ctrs = grp["center"].to_numpy(dtype=np.int64)
            vals = grp["p_bind"].to_numpy(dtype=np.float32)
            # Collapse duplicate centers to max p_bind so bedGraph intervals are strictly non-overlapping
            order = np.argsort(ctrs, kind="stable")
            ctrs, vals = ctrs[order], vals[order]
            u_c, idx_f = np.unique(ctrs, return_index=True)
            max_v = np.maximum.reduceat(vals, idx_f)
            ok = (u_c >= 0) & (u_c < clen)
            if np.any(ok):
                fp_map[ch_s] = (u_c[ok], u_c[ok] + 1, max_v[ok])
        fp_bg = Path(f"{prefix}_footprint_scores.bedGraph")
        export_bedgraph(fp_map, fp_bg, chrom_order=target_chroms)
        out_files["footprint_bedgraph"] = str(fp_bg)
        if write_bigwig and chrom_lens_out:
            fp_bw = Path(f"{prefix}_footprint_scores.bw")
            export_bigwig(fp_map, chrom_lens_out, fp_bw)
            out_files["footprint_bigwig"] = str(fp_bw)

    return out_files


# ============================================================================
# 4. Cis-regulatory link exporters: BEDPE, UCSC interact, Cicero/Signac Links
# ============================================================================
def _build_tss_lookup(tss_df: Optional[pd.DataFrame]) -> Dict[Tuple[str, str], Tuple[int, str]]:
    out: Dict[Tuple[str, str], Tuple[int, str]] = {}
    if tss_df is None or len(tss_df) == 0:
        return out
    has_strand = "strand" in tss_df.columns
    for row in tss_df.itertuples(index=False):
        key = (str(row.chrom), str(row.gene_name))
        if key not in out:
            st = str(getattr(row, "strand", ".")) if has_strand else "."
            if st not in ("+", "-", "."):
                st = "."
            out[key] = (int(row.tss), st)
    return out


def export_links_bedpe(
    links_df: pd.DataFrame,
    tss_df: Optional[pd.DataFrame],
    path: PathLike,
    *,
    only_significant: bool = True,
    tss_half_width: int = 500,
    chrom_order: Optional[Sequence[str]] = None,
) -> Path:
    """Export enhancer-to-gene links in standard 10-column sorted BEDPE format (`bedtools`/`IGV`/`Signac Links`)."""
    out_p = Path(path)
    df = links_df
    if only_significant and "significant" in df.columns:
        df = df[df["significant"].astype(bool)]

    tss_map = _build_tss_lookup(tss_df)
    order_map = {str(c): i for i, c in enumerate(chrom_order)} if chrom_order is not None else None
    hw = max(1, int(tss_half_width))
    rows: List[Tuple[Tuple[int, str], int, int, int, int, str, str, float, str]] = []

    if len(df) > 0:
        has_pl = "p_link" in df.columns
        has_dist = "distance_bp" in df.columns
        for row in df.itertuples(index=False):
            ch = str(row.chrom)
            s1 = max(0, int(row.start))
            e1 = max(s1 + 1, int(row.end))
            gname = str(row.gene_name)
            if (ch, gname) in tss_map:
                tss_pos, strand2 = tss_map[(ch, gname)]
            else:
                mid = (s1 + e1) // 2
                tss_pos = max(0, mid + (int(row.distance_bp) if has_dist else 0))
                strand2 = "."
            s2 = max(0, tss_pos - hw)
            e2 = max(s2 + 1, tss_pos + hw)
            sc = float(row.p_link) if has_pl else float(getattr(row, "z_link", 0.0))
            if not math.isfinite(sc):
                sc = 0.0
            rows.append((_chrom_sort_key(ch, order_map), s1, e1, s2, e2, ch, f"{gname}:{ch}:{s1}-{e1}", sc, strand2))

    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
    with _open_text_out(out_p) as fh:
        for _, s1, e1, s2, e2, ch, nm, sc, st2 in rows:
            fh.write(f"{ch}\t{s1}\t{e1}\t{ch}\t{s2}\t{e2}\t{nm}\t{sc:.6f}\t.\t{st2}\n")
    return out_p


def export_links_interact(
    links_df: pd.DataFrame,
    tss_df: Optional[pd.DataFrame],
    path: PathLike,
    *,
    only_significant: bool = True,
    tss_half_width: int = 500,
    track_name: str = "intaglio_links",
) -> Path:
    """Export enhancer-to-gene links in standard UCSC Genome Browser 18-column `interact` (BED5+13) format."""
    out_p = Path(path)
    df = links_df
    if only_significant and "significant" in df.columns:
        df = df[df["significant"].astype(bool)]
    tss_map = _build_tss_lookup(tss_df)
    hw = max(1, int(tss_half_width))
    rows = []
    if len(df) > 0:
        has_pl = "p_link" in df.columns
        for row in df.itertuples(index=False):
            ch = str(row.chrom)
            s1 = max(0, int(row.start))
            e1 = max(s1 + 1, int(row.end))
            gname = str(row.gene_name)
            if (ch, gname) in tss_map:
                tss_pos, st2 = tss_map[(ch, gname)]
            else:
                dist = int(getattr(row, "distance_bp", 0)) if hasattr(row, "distance_bp") else 0
                tss_pos, st2 = max(0, (s1 + e1) // 2 + dist), "."
            s2 = max(0, tss_pos - hw)
            e2 = max(s2 + 1, tss_pos + hw)
            span_s = min(s1, s2)
            span_e = max(e1, e2)
            val = float(row.p_link) if has_pl else float(getattr(row, "z_link", 0.0))
            if not math.isfinite(val):
                val = 0.0
            sc = int(max(0, min(1000, round(1000.0 * val)))) if has_pl else int(max(0, min(1000, round(val * 100.0))))
            rows.append((ch, span_s, span_e, f"{gname}:{ch}:{s1}-{e1}", sc, val, s1, e1, s2, e2, gname, st2))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    with _open_text_out(out_p) as fh:
        fh.write(f'track type=interact name="{track_name}" interactDirectional=true\n')
        for ch, ss, se, nm, sc, val, s1, e1, s2, e2, gname, st2 in rows:
            fh.write(
                f"{ch}\t{ss}\t{se}\t{nm}\t{sc}\t{val:.6f}\t.\t0\t"
                f"{ch}\t{s1}\t{e1}\tenhancer\t.\t"
                f"{ch}\t{s2}\t{e2}\t{gname}\t{st2}\n"
            )
    return out_p


def export_links_cicero(
    links_df: pd.DataFrame,
    tss_df: Optional[pd.DataFrame],
    path: PathLike,
    *,
    only_significant: bool = False,
    tss_half_width: int = 500,
) -> Path:
    """Export enhancer-to-gene links in Cicero / Signac 3-column (`Peak1, Peak2, coaccess`) CSV/TSV format."""
    out_p = Path(path)
    df = links_df
    if only_significant and "significant" in df.columns:
        df = df[df["significant"].astype(bool)]
    tss_map = _build_tss_lookup(tss_df)
    hw = max(1, int(tss_half_width))
    sep = "," if str(out_p).lower().endswith((".csv", ".csv.gz")) else "\t"
    with _open_text_out(out_p) as fh:
        fh.write(f"Peak1{sep}Peak2{sep}coaccess\n")
        if len(df) > 0:
            has_pl = "p_link" in df.columns
            for row in df.itertuples(index=False):
                ch = str(row.chrom)
                s1 = max(0, int(row.start))
                e1 = max(s1 + 1, int(row.end))
                gname = str(row.gene_name)
                if (ch, gname) in tss_map:
                    tss_pos, _ = tss_map[(ch, gname)]
                else:
                    dist = int(getattr(row, "distance_bp", 0)) if hasattr(row, "distance_bp") else 0
                    tss_pos = max(0, (s1 + e1) // 2 + dist)
                s2 = max(0, tss_pos - hw)
                e2 = max(s2 + 1, tss_pos + hw)
                val = float(row.p_link) if has_pl else float(getattr(row, "z_link", 0.0))
                if not math.isfinite(val):
                    val = 0.0
                fh.write(f"{ch}_{s1}_{e1}{sep}{ch}_{s2}_{e2}{sep}{val:.6f}\n")
    return out_p


# ============================================================================
# 5. Scanpy / SnapATAC2 / Muon AnnData & MuData exporters
# ============================================================================
def _h5_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object columns to plain strings for clean AnnData HDF5 serialization."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].astype(str)
    return out


def _knn_to_csr(
    knn_indices: np.ndarray,
    Z: np.ndarray,
    n_cells: int,
    knn_distances: Optional[np.ndarray] = None,
) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
    idx = np.asarray(knn_indices, dtype=np.int32)
    if idx.ndim != 2 or idx.shape[0] != n_cells:
        raise ValueError("Invalid kNN index shape.")
    k = idx.shape[1]
    rows = np.repeat(np.arange(n_cells, dtype=np.int32), k)
    cols = idx.ravel()
    in_bounds = (cols >= 0) & (cols < n_cells)
    if knn_distances is not None:
        vals = np.asarray(knn_distances, dtype=np.float32).ravel()
    elif Z.shape[1] > 0:
        safe_c = np.where(in_bounds, cols, 0)
        diff = Z[rows] - Z[safe_c]
        vals = np.linalg.norm(diff, axis=1).astype(np.float32)
    else:
        vals = np.ones(rows.size, dtype=np.float32)
    valid = in_bounds & np.isfinite(vals)
    D = sp.csr_matrix((vals[valid], (rows[valid], cols[valid])), shape=(n_cells, n_cells), dtype=np.float32)
    med_d = float(np.median(vals[valid & (vals > 0)])) if np.any(valid & (vals > 0)) else 1.0
    w = np.exp(-vals[valid] / max(med_d, 1e-6)).astype(np.float32)
    C = sp.csr_matrix((w, (rows[valid], cols[valid])), shape=(n_cells, n_cells), dtype=np.float32)
    C = C.maximum(C.T).tocsr()
    return D, C


def to_anndata(
    dataset: ChromatinDataset,
    *,
    embedding: Optional[Any] = None,
    gene_activity: Optional[Tuple[Any, Sequence[str]]] = None,
    motif_deviations: Optional[pd.DataFrame] = None,
    elements_df: Optional[pd.DataFrame] = None,
    links_df: Optional[pd.DataFrame] = None,
    path: Optional[PathLike] = None,
):
    """Export an INTAGLIO ``ChromatinDataset`` (plus optional embedding/QC/elements/links) to Scanpy/SnapATAC2 ``AnnData``.

    Feature ``var_names`` use standard ``chrom:start-end`` strings alongside explicit ``var['chrom','start','end','gc']``
    columns for lossless round-trip compatibility with ``intaglio.from_anndata()``.
    """
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError("to_anndata() requires `anndata` (pip install anndata).") from exc

    if isinstance(dataset.X_leaf, CompactChromatinStore):
        X = dataset.X_leaf.tocsr().astype(np.float32, copy=False)
    elif sp.isspmatrix_csr(dataset.X_leaf):
        X = dataset.X_leaf
    else:
        X = sp.csr_matrix(dataset.X_leaf, dtype=np.float32)

    n_cells, n_leaves = X.shape
    barcodes = [str(b) for b in dataset.barcodes]

    obs_dict: Dict[str, Any] = {
        "n_frags": np.asarray(dataset.cell_nfrag, dtype=np.float64),
        "n_collisions": np.asarray(dataset.cell_collisions, dtype=np.int64),
    }
    if dataset.sample_labels is not None:
        obs_dict["sample"] = np.asarray(dataset.sample_labels, dtype=str)
    if getattr(dataset, "cell_qc", None) is not None and len(dataset.cell_qc) == n_cells:
        for col in dataset.cell_qc.columns:
            if col not in obs_dict:
                obs_dict[col] = dataset.cell_qc[col].to_numpy()
    obs = pd.DataFrame(obs_dict, index=pd.Index(barcodes, name="barcode"))

    chrom_names = np.asarray(dataset.chroms, dtype=object)[dataset.leaf_chrom_idx]
    starts = np.asarray(dataset.leaf_start_bp, dtype=np.int64)
    widths = np.asarray(dataset.leaf_width_bp, dtype=np.int64)
    ends = starts + widths
    var_names = [f"{c}:{int(s)}-{int(e)}" for c, s, e in zip(chrom_names, starts, ends)]
    var = pd.DataFrame(
        {
            "chrom": [str(c) for c in chrom_names],
            "start": starts,
            "end": ends,
            "width_bp": widths.astype(np.int32),
            "gc": np.asarray(dataset.leaf_gc, dtype=np.float32),
        },
        index=pd.Index(var_names, name="region"),
    )

    obsm: Dict[str, np.ndarray] = {}
    obsp: Dict[str, sp.csr_matrix] = {}
    uns: Dict[str, Any] = {
        "intaglio_physics": {
            "nfr_mode_bp": float(dataset.physics.nfr_mode_bp),
            "nfr_upper_bp": int(dataset.physics.nfr_upper_bp),
            "nuc_repeat_bp": int(dataset.physics.nuc_repeat_bp),
            "leaf_bp": int(dataset.physics.leaf_bp),
            "has_nucleosome_periodicity": bool(dataset.physics.has_nucleosome_periodicity),
        },
        "chrom_lengths": {str(k): int(v) for k, v in dataset.chrom_lengths.items()},
    }

    if embedding is not None:
        Z = np.asarray(embedding.embedding, dtype=np.float32)
        if Z.shape[0] != n_cells:
            raise ValueError(f"embedding has {Z.shape[0]} rows != dataset n_cells {n_cells}.")
        obsm["X_intaglio"] = Z
        if getattr(embedding, "doublet_collision_z", None) is not None:
            obs["doublet_collision_z"] = np.asarray(embedding.doublet_collision_z, dtype=np.float32)
        knn_idx = getattr(embedding, "knn_indices", None)
        if knn_idx is not None:
            knn_dist = getattr(embedding, "knn_distances", None)
            D, C = _knn_to_csr(knn_idx, Z, n_cells, knn_distances=knn_dist)
            obsp["distances"] = D
            obsp["connectivities"] = C
            uns["neighbors"] = {
                "params": {"n_neighbors": int(knn_idx.shape[1]), "method": "intaglio"},
                "connectivities_key": "connectivities",
                "distances_key": "distances",
            }

    if motif_deviations is not None:
        if len(motif_deviations) != n_cells:
            raise ValueError(f"motif_deviations has {len(motif_deviations)} rows != dataset n_cells {n_cells}.")
        obsm["X_motif_deviations"] = motif_deviations.to_numpy(dtype=np.float32)
        uns["motif_deviation_names"] = [str(c) for c in motif_deviations.columns]

    if gene_activity is not None:
        ga_mat, ga_names = gene_activity
        ga_arr = ga_mat.tocsr().astype(np.float32, copy=False) if sp.issparse(ga_mat) else np.asarray(ga_mat, dtype=np.float32)
        if ga_arr.shape[0] != n_cells:
            raise ValueError(f"gene_activity has {ga_arr.shape[0]} rows != dataset n_cells {n_cells}.")
        obsm["X_gene_activity"] = ga_arr
        uns["gene_activity_names"] = [str(g) for g in ga_names]

    if elements_df is not None:
        uns["intaglio_elements"] = _h5_safe_df(elements_df)
    if links_df is not None:
        uns["intaglio_links"] = _h5_safe_df(links_df)

    adata = ad.AnnData(X=X, obs=obs, var=var, obsm=obsm, obsp=obsp, uns=uns)
    if path is not None:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(str(out_p))
    return adata


def to_mudata(
    dataset: ChromatinDataset,
    *,
    rna_adata: Optional[Any] = None,
    embedding: Optional[Any] = None,
    gene_activity: Optional[Tuple[Any, Sequence[str]]] = None,
    motif_deviations: Optional[pd.DataFrame] = None,
    elements_df: Optional[pd.DataFrame] = None,
    links_df: Optional[pd.DataFrame] = None,
    path: Optional[PathLike] = None,
):
    """Export an INTAGLIO dataset + optional RNA, gene activity, and motif deviations to a Muon ``MuData`` container."""
    try:
        import anndata as ad
        import mudata as md
    except ImportError as exc:
        raise ImportError("to_mudata() requires `anndata` and `mudata` (pip install anndata mudata).") from exc

    atac_ad = to_anndata(
        dataset,
        embedding=embedding,
        elements_df=elements_df,
        links_df=links_df,
    )
    mods: Dict[str, Any] = {"atac": atac_ad}
    if rna_adata is not None:
        mods["rna"] = rna_adata
    if gene_activity is not None:
        ga_mat, ga_names = gene_activity
        X_ga = ga_mat if sp.issparse(ga_mat) else (
            sp.csr_matrix(ga_mat.toarray(), dtype=np.float32) if hasattr(ga_mat, "toarray")
            else sp.csr_matrix(np.asarray(ga_mat, dtype=np.float32))
        )
        mods["gene_activity"] = ad.AnnData(
            X=X_ga,
            obs=pd.DataFrame(index=atac_ad.obs_names.copy()),
            var=pd.DataFrame(index=pd.Index([str(g) for g in ga_names], name="gene")),
        )
    if motif_deviations is not None:
        mods["motif_deviations"] = ad.AnnData(
            X=motif_deviations.to_numpy(dtype=np.float32),
            obs=pd.DataFrame(index=atac_ad.obs_names.copy()),
            var=pd.DataFrame(index=pd.Index([str(c) for c in motif_deviations.columns], name="motif")),
        )

    mdata = md.MuData(mods)
    if path is not None:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        mdata.write_h5mu(str(out_p))
    return mdata
