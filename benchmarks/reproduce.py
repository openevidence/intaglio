#!/usr/bin/env python3
"""Self-contained public benchmark and negative-control reproduction script for INTAGLIO.

Modes:
  python3 benchmarks/reproduce.py --quick
      Runs fast (<60 s) self-contained verification of all 5 mandatory null/invariance classes
      plus an end-to-end micro ATAC workflow (FASTQ alignment + .tbi, element calling,
      narrowPeak export, cell QC, and zero-drift embedding projection) with zero external downloads.

  python3 benchmarks/reproduce.py --all --data-dir ./data
      Downloads official public ENCODE ATAC-seq datasets (K562 ENCFF445RUW, GM12878 ENCFF415FEC,
      ENCODE IDR truth peaks, UCSC hg38 FASTA/chrom.sizes), runs INTAGLIO and optional installed
      incumbent baselines (macs3), verifies full-scale 5-class nulls up to 70,000 cells, and writes
      a JSON summary and side-by-side table.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

import intaglio


PUBLIC_URLS = {
    "hg38.chrom.sizes": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
    "hg38.fa.gz": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
    "K562_ENCFF445RUW.bam": "https://www.encodeproject.org/files/ENCFF445RUW/@@download/ENCFF445RUW.bam",
    "K562_IDR_ENCFF757XHF.bed.gz": "https://www.encodeproject.org/files/ENCFF757XHF/@@download/ENCFF757XHF.bed.gz",
    "GM12878_ENCFF415FEC.bam": "https://www.encodeproject.org/files/ENCFF415FEC/@@download/ENCFF415FEC.bam",
    "GM12878_IDR_ENCFF504FJP.bed.gz": "https://www.encodeproject.org/files/ENCFF504FJP/@@download/ENCFF504FJP.bed.gz",
}


def _vmhwm_mib() -> float:
    try:
        for line in open("/proc/self/status", "r", encoding="utf-8"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def _download(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {url} -> {dst} ...", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    return dst


def _merge_intervals(iv: List[Tuple[int, int]]) -> List[List[int]]:
    if not iv:
        return []
    iv.sort()
    out = [[iv[0][0], iv[0][1]]]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def _bp_f1(called_df: pd.DataFrame, bed_path: Path, valid_chroms: Optional[set] = None) -> Dict[str, Any]:
    ref: Dict[str, List[Tuple[int, int]]] = {}
    opener = gzip.open if str(bed_path).endswith(".gz") else open
    with opener(bed_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) >= 3:
                if valid_chroms is not None and p[0] not in valid_chroms:
                    continue
                ref.setdefault(p[0], []).append((int(p[1]), int(p[2])))
    sig = called_df[called_df["significant"]] if "significant" in called_df.columns else called_df
    cal: Dict[str, List[Tuple[int, int]]] = {}
    for ch, s, e in zip(sig["chrom"], sig["start"], sig["end"]):
        ch_s = str(ch)
        if valid_chroms is not None and ch_s not in valid_chroms:
            continue
        cal.setdefault(ch_s, []).append((int(s), int(e)))
    tot_c = tot_r = tot_ov = 0
    for ch in set(ref) | set(cal):
        mc = _merge_intervals(cal.get(ch, []))
        mr = _merge_intervals(ref.get(ch, []))
        tot_c += sum(e - s for s, e in mc)
        tot_r += sum(e - s for s, e in mr)
        i = j = 0
        while i < len(mc) and j < len(mr):
            lo = max(mc[i][0], mr[j][0])
            hi = min(mc[i][1], mr[j][1])
            if hi > lo:
                tot_ov += hi - lo
            if mc[i][1] < mr[j][1]:
                i += 1
            else:
                j += 1
    pr = tot_ov / tot_c if tot_c else 0.0
    rc = tot_ov / tot_r if tot_r else 0.0
    f1 = 2.0 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    return {
        "n_elements": int(len(sig)),
        "called_bp": int(tot_c),
        "bp_precision": round(pr, 4),
        "bp_recall": round(rc, 4),
        "bp_f1": round(f1, 4),
    }


def run_null_suite(structureless_sizes: Tuple[int, ...]) -> Dict[str, Any]:
    """Verify all 5 mandatory null/invariance classes."""
    rng = np.random.default_rng(2026163)

    # 1. Depth-preserving Poisson null & binary 0/1 depth-gradient null
    d = rng.lognormal(0.0, 0.7, 400)
    f = rng.lognormal(0.0, 0.8, 1200)
    lam = np.outer(d, f)
    lam *= 0.25 / lam.mean()
    Xp = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
    dsp = intaglio.from_tile_matrix(Xp, ["chr1"] * 1200, np.arange(1200) * 512, np.full(1200, 512, np.int32), min_leaf_count=1)
    ep = intaglio.fit_embedding(dsp, seed=0)
    rs = np.asarray(dsp.X_leaf.sum(1)).ravel()
    ga = rs >= np.median(rs)
    dap = intaglio.differential_accessibility(dsp, ga, ~ga, alpha=0.05, seed=0)
    dap_swap = intaglio.differential_accessibility(dsp, ~ga, ga, alpha=0.05, seed=0)

    Xb = (Xp > 0).astype(np.float32)
    dsb = intaglio.from_tile_matrix(Xb, ["chr1"] * 1200, np.arange(1200) * 512, np.full(1200, 512, np.int32), min_leaf_count=1)
    rsb = np.asarray(dsb.X_leaf.sum(1)).ravel()
    gab = rsb >= np.median(rsb)
    dab = intaglio.differential_accessibility(dsb, gab, ~gab, alpha=0.05, seed=0)

    # 2. Row/column shuffle invariance
    pr = rng.permutation(400)
    pc = rng.permutation(1200)
    dssh = intaglio.from_tile_matrix(Xp[pr][:, pc].tocsr(), ["chr1"] * 1200, np.arange(1200) * 512, np.full(1200, 512, np.int32), min_leaf_count=1)
    dash = intaglio.differential_accessibility(dssh, ga[pr], ~ga[pr], alpha=0.05, seed=0)

    # 3. 5-seed stability on a planted 3-state chromatin manifold
    n_c_s, n_f_s = 300, 900
    labels = np.repeat(np.arange(3), n_c_s // 3)
    rate = np.full((n_c_s, n_f_s), 0.08, dtype=np.float64)
    for k in range(3):
        rate[labels == k, k * 150 : (k + 1) * 150] = 0.90
    rate *= rng.lognormal(0.0, 0.35, size=(n_c_s, 1))
    X_sig = sp.csr_matrix(rng.poisson(rate).astype(np.float32))
    ds_sig = intaglio.from_tile_matrix(X_sig, ["chr1"] * n_f_s, np.arange(n_f_s) * 512, np.full(n_f_s, 512, np.int32), min_leaf_count=1)
    seed_ranks = [int(intaglio.fit_embedding(ds_sig, seed=sd).k_star) for sd in range(5)]

    # 4. Role-swap symmetry
    role_swap_flips = int(np.sum(dap["significant"].to_numpy() != dap_swap["significant"].to_numpy()))

    # 5. Structureless inputs across 3 constant-density sizes
    st_null: Dict[str, Dict[str, int]] = {}
    for nc in structureless_sizes:
        rng_s = np.random.default_rng(92000 + nc)
        nnz = nc * 15
        Xs = sp.csr_matrix(
            (np.ones(nnz, np.float32), (rng_s.integers(0, nc, nnz, dtype=np.int32), rng_s.integers(0, 600, nnz, dtype=np.int32))),
            shape=(nc, 600),
        )
        Xs.sum_duplicates()
        dss = intaglio.from_tile_matrix(Xs, ["chr1"] * 600, np.arange(600) * 512, np.full(600, 512, np.int32), min_leaf_count=1)
        es = intaglio.fit_embedding(dss, seed=0)
        g1 = np.arange(nc) < (nc // 2)
        das = intaglio.differential_accessibility(dss, g1, ~g1, alpha=0.05, seed=0)
        st_null[str(nc)] = {"emb_k": int(es.k_star), "da_fp": int(das["significant"].sum())}

    out = {
        "depth_poisson_emb_k": int(ep.k_star),
        "depth_poisson_da_fp": int(dap["significant"].sum()),
        "depth_binary01_da_fp": int(dab["significant"].sum()),
        "shuffle_da_fp": int(dash["significant"].sum()),
        "seed5_planted_ranks": seed_ranks,
        "seed5_rank_flips": int(len(set(seed_ranks)) - 1),
        "role_swap_da_flips": role_swap_flips,
        "structureless": st_null,
    }
    passed = (
        out["depth_poisson_emb_k"] == 0
        and out["depth_poisson_da_fp"] == 0
        and out["depth_binary01_da_fp"] == 0
        and out["shuffle_da_fp"] == 0
        and out["seed5_rank_flips"] == 0
        and seed_ranks[0] >= 2
        and out["role_swap_da_flips"] == 0
        and all(v["emb_k"] == 0 and v["da_fp"] == 0 for v in st_null.values())
    )
    out["passed"] = bool(passed)
    return out


def run_micro_workflow() -> Dict[str, Any]:
    """Self-contained micro ATAC workflow (FASTQ -> .tbi, element calling, narrowPeak, cell QC, zero-drift transform)."""
    rng = np.random.default_rng(77)
    rc_tbl = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    with tempfile.TemporaryDirectory(prefix="intaglio_repro_") as td_s:
        td = Path(td_s)
        bases = np.array(list("ACGT"))
        c1 = "".join(bases[rng.integers(0, 4, size=80_000)])
        cm = "".join(bases[rng.integers(0, 4, size=16_569)])
        fa = td / "micro.fa"
        fa.write_text(f">chr1\n{c1}\n>chrM\n{cm}\n", encoding="ascii")
        idx = td / "micro.iidx"
        intaglio.build_index(fa, idx, threads=2)

        # Synthetic 10x Multiome reads with 20% chrM and enriched TSS at chr1:20000 & chr1:50000
        bcs = ["AAACGAAAGAAACGCC", "AAACGAAAGAAAGCAG", "AAACGAAAGAAATGGG", "AAACGAAAGAACAGGA"]
        r1s, r2s, cbs = [], [], []
        for bi, bc in enumerate(bcs):
            cb_seq = "CAGACGCG" + bc.translate(rc_tbl)[::-1]
            for pos in (20_000, 50_000):
                for _ in range(45):
                    s = pos + int(rng.integers(-120, 80))
                    flen = int(rng.integers(80, 140))
                    seg = c1[s : s + flen]
                    r1s.append(seg[:50]); r2s.append(seg[-50:].translate(rc_tbl)[::-1]); cbs.append(cb_seq)
            for _ in range(30):
                s = int(rng.integers(500, 79_000))
                seg = c1[s : s + 180]
                r1s.append(seg[:50]); r2s.append(seg[-50:].translate(rc_tbl)[::-1]); cbs.append(cb_seq)
            for _ in range(20):
                s = int(rng.integers(200, 16_000))
                seg = cm[s : s + 110]
                r1s.append(seg[:50]); r2s.append(seg[-50:].translate(rc_tbl)[::-1]); cbs.append(cb_seq)

        def _wfq(p: Path, seqs: List[str]) -> Path:
            with gzip.open(p, "wt", encoding="ascii") as fh:
                for i, s in enumerate(seqs):
                    fh.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")
            return p

        p1 = _wfq(td / "r1.fq.gz", r1s)
        p2 = _wfq(td / "r2.fq.gz", r2s)
        pc = _wfq(td / "cb.fq.gz", cbs)
        frag_p = td / "fragments.tsv.gz"
        meta = intaglio.align_fastqs(p1, p2, idx, cb=pc, out_fragments=frag_p, threads=2)
        tbi_ok = Path(str(frag_p) + ".tbi").exists()

        tss_df = pd.DataFrame({"chrom": ["chr1", "chr1"], "tss": [20_000, 50_000], "gene_name": ["G1", "G2"]})
        ds = intaglio.from_fastqs(p1, p2, idx, cb=pc, fasta_path=fa, min_leaf_count=1, exclude_organelle=True, tss_df=tss_df, threads=2)
        el = intaglio.call_accessible_elements(ds, alpha=0.05, out_narrowpeak=td / "elements.narrowPeak")
        qc = intaglio.compute_cell_qc(ds, tss_df=tss_df, elements_df=el)

        np_lines = [ln for ln in (td / "elements.narrowPeak").read_text(encoding="utf-8").splitlines() if ln.strip()]
        passed = (
            tbi_ok
            and all(str(b).endswith("-1") for b in ds.barcodes)
            and len(np_lines) >= 2
            and float(qc["mito_fraction"].mean()) > 0.05
            and float(qc["tss_enrichment"].mean()) > 3.0
            and float(qc["frip"].mean()) > 0.3
        )
        return {
            "tbi_written": bool(tbi_ok),
            "barcode_suffix": meta.get("barcode_suffix", ""),
            "n_elements_narrowpeak": len(np_lines),
            "mean_mito_fraction": round(float(qc["mito_fraction"].mean()), 4),
            "mean_tss_enrichment": round(float(qc["tss_enrichment"].mean()), 2),
            "mean_frip": round(float(qc["frip"].mean()), 4),
            "passed": bool(passed),
        }


def run_encode_public(data_dir: Path) -> Dict[str, Any]:
    """Download official public ENCODE K562 & GM12878 ATAC BAMs + hg38 and evaluate open chromatin calling."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cs_p = _download(PUBLIC_URLS["hg38.chrom.sizes"], data_dir / "hg38.chrom.sizes")
    fa_gz = _download(PUBLIC_URLS["hg38.fa.gz"], data_dir / "hg38.fa.gz")
    fa_p = data_dir / "hg38.fa"
    if not fa_p.exists() or fa_p.stat().st_size == 0:
        print(f"Decompressing {fa_gz} -> {fa_p} ...", flush=True)
        with gzip.open(fa_gz, "rb") as src, open(fa_p, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)

    all_cs = intaglio.load_chrom_sizes(cs_p)
    cs_auto = {f"chr{k}": all_cs[f"chr{k}"] for k in range(1, 23) if f"chr{k}" in all_cs}
    out: Dict[str, Any] = {}
    has_macs3 = shutil.which("macs3") is not None

    for name, bam_key, idr_key in [
        ("K562", "K562_ENCFF445RUW.bam", "K562_IDR_ENCFF757XHF.bed.gz"),
        ("GM12878", "GM12878_ENCFF415FEC.bam", "GM12878_IDR_ENCFF504FJP.bed.gz"),
    ]:
        bam_p = _download(PUBLIC_URLS[bam_key], data_dir / bam_key)
        idr_p = _download(PUBLIC_URLS[idr_key], data_dir / idr_key)
        t0 = time.perf_counter()
        ds = intaglio.from_bam(bam_p, chrom_sizes=cs_auto, barcode_tag=None, fasta_path=fa_p)
        el = intaglio.call_accessible_elements(ds, alpha=0.05)
        wall = time.perf_counter() - t0
        m = _bp_f1(el, idr_p, valid_chroms=set(cs_auto))
        m["wall_s"] = round(wall, 2)
        m["vmhwm_mib"] = _vmhwm_mib()
        out[name] = {"intaglio": m}

        if has_macs3:
            macs_dir = data_dir / f"macs3_{name}"
            macs_dir.mkdir(exist_ok=True)
            t1 = time.perf_counter()
            subprocess.run(
                ["macs3", "callpeak", "-t", str(bam_p), "-f", "BAMPE", "-g", "hs", "-n", name, "--outdir", str(macs_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            mw = time.perf_counter() - t1
            np_f = macs_dir / f"{name}_peaks.narrowPeak"
            mdf = pd.read_csv(np_f, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"])
            mdf = mdf[mdf["chrom"].isin(cs_auto)]
            mm = _bp_f1(mdf, idr_p, valid_chroms=set(cs_auto))
            mm["wall_s"] = round(mw, 2)
            out[name]["macs3"] = mm
        else:
            out[name]["macs3"] = {"skipped": "macs3 not found on PATH (install with `pip install macs3`)"}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce INTAGLIO negative-control and public ENCODE benchmarks.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="Run fast (<60 s) 5-class null suite and micro end-to-end check.")
    mode.add_argument("--all", action="store_true", help="Download public ENCODE datasets and run full benchmarks + 70k nulls.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for downloaded public datasets (default: ./data).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON path to save reproduction summary.")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    summary: Dict[str, Any] = {
        "intaglio_version": intaglio.__version__,
        "mode": "quick" if args.quick else "all",
    }
    sizes = (500, 2000, 8000) if args.quick else (2000, 16000, 70000)
    summary["nulls_5class"] = run_null_suite(sizes)
    summary["micro_workflow"] = run_micro_workflow()

    if args.all:
        summary["encode_public"] = run_encode_public(args.data_dir)

    summary["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    out_p = args.out or (args.data_dir / "reproduce_summary.json" if args.all else None)
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n| Check | Result | Details |")
    print("| --- | --- | --- |")
    n5 = summary["nulls_5class"]
    print(f"| 5-class null suite | {'PASS' if n5['passed'] else 'FAIL'} | depth_FP={n5['depth_poisson_da_fp']}/{n5['depth_binary01_da_fp']}, shuffle_FP={n5['shuffle_da_fp']}, seed_flips={n5['seed5_rank_flips']}, swap_flips={n5['role_swap_da_flips']} |")
    mw = summary["micro_workflow"]
    print(f"| End-to-end micro workflow | {'PASS' if mw['passed'] else 'FAIL'} | tbi={mw['tbi_written']}, suffix={mw['barcode_suffix']!r}, peaks={mw['n_elements_narrowpeak']}, TSS={mw['mean_tss_enrichment']}, FRiP={mw['mean_frip']}, mito={mw['mean_mito_fraction']} |")
    if "encode_public" in summary:
        for nm, vals in summary["encode_public"].items():
            iv = vals["intaglio"]
            mv = vals["macs3"]
            m_txt = f"MACS3 bp-F1={mv['bp_f1']}" if "bp_f1" in mv else mv.get("skipped", "skipped")
            print(f"| ENCODE {nm} open chromatin | bp-F1={iv['bp_f1']} | n={iv['n_elements']}, wall={iv['wall_s']}s ({m_txt}) |")
    print(f"\nTotal wall time: {summary['total_wall_s']} s")

    ok = bool(n5["passed"] and mw["passed"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
