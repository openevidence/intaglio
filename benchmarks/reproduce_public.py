#!/usr/bin/env python3
"""Clean, self-contained public reproducibility & verification script for INTAGLIO (intaglio-atac).

Zero private paths, zero external downloads, works on a fresh base `pip install intaglio-atac`
(and automatically runs additional FASTA/footprinting/bigWig/Tabix/AnnData checks when those
optional extras are installed).

Usage:
    python3 reproduce_public.py
    python3 reproduce_public.py --out summary.json
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp

import intaglio


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _is_gzip(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def _write_fq_gz(path: Path, seqs: List[str]) -> Path:
    with gzip.open(path, "wt", encoding="ascii") as fh:
        for i, seq in enumerate(seqs):
            fh.write(f"@read_{i}\n{seq}\n+\n{'I' * len(seq)}\n")
    return path


def _validate_narrowpeak(path: Path, chrom_lengths: Dict[str, int]) -> Dict[str, Any]:
    opener = gzip.open if _is_gzip(path) else open
    lines = [ln for ln in opener(path, "rt", encoding="utf-8").read().splitlines() if ln.strip()]
    prev_key = None
    for ln in lines:
        cols = ln.split("\t")
        assert len(cols) == 10, f"Expected 10 narrowPeak columns, got {len(cols)}"
        ch, s, e, name, score, strand, sig, pv, qv, peak = (
            cols[0], int(cols[1]), int(cols[2]), cols[3], int(cols[4]),
            cols[5], float(cols[6]), float(cols[7]), float(cols[8]), int(cols[9]),
        )
        assert ch in chrom_lengths, f"Unknown chrom {ch}"
        assert 0 <= s < e <= chrom_lengths[ch], f"Invalid interval {ch}:{s}-{e}"
        assert name and not any(c.isspace() for c in name)
        assert 0 <= score <= 1000, f"Score out of [0,1000]: {score}"
        assert strand in (".", "+", "-"), f"Invalid strand: {strand}"
        assert math.isfinite(sig) and sig >= 0.0
        assert math.isfinite(pv) and pv >= 0.0
        assert math.isfinite(qv) and qv >= 0.0
        assert 0 <= peak < (e - s), f"Summit offset out of range: {peak} for width {e - s}"
        key = (ch, s, e)
        if prev_key is not None and key[0] == prev_key[0]:
            assert (key[1], key[2]) >= (prev_key[1], prev_key[2]), "narrowPeak not coordinate-sorted"
        prev_key = key
    return {"n_peaks": len(lines), "is_gzip": _is_gzip(path)}


def run_all() -> Dict[str, Any]:
    t0 = time.perf_counter()
    summary: Dict[str, Any] = {
        "intaglio_version": intaglio.__version__,
        "optional_packages": {
            p: _has_pkg(p) for p in ("pyfaidx", "pysam", "anndata", "pyBigWig")
        },
        "checks": {},
    }

    # 1. Native C++20 engine check
    lib = intaglio._native.get_native_lib()
    assert lib is not None, "Native C++20 core (libintaglio_core) failed to load"
    n_threads = int(lib.intaglio_aj2_threads())
    summary["checks"]["native_core"] = {"passed": True, "openmp_threads": n_threads}

    rng = np.random.default_rng(20260163)
    rc_tbl = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    bases = np.array(list("ACGT"))

    with tempfile.TemporaryDirectory(prefix="intaglio_public_repro_") as td_s:
        td = Path(td_s)

        # 2. Synthetic genome (chr1, chr2, chrM) + 10x Multiome FASTQ alignment + .tbi
        c1 = "".join(bases[rng.integers(0, 4, size=100_000)])
        c2 = "".join(bases[rng.integers(0, 4, size=60_000)])
        cm = "".join(bases[rng.integers(0, 4, size=16_569)])
        motif_seq = "CCACTAGGGGGCG"
        c1 = c1[:20_040] + motif_seq + c1[20_040 + len(motif_seq):]
        c1 = c1[:60_040] + motif_seq + c1[60_040 + len(motif_seq):]
        fa = td / "synthetic.fa"
        fa.write_text(f">chr1\n{c1}\n>chr2\n{c2}\n>chrM\n{cm}\n", encoding="ascii")
        cs = {"chr1": len(c1), "chr2": len(c2)}

        idx = td / "synthetic.iidx"
        idx_meta = intaglio.build_index(fa, idx, threads=2)

        bcs_raw = ["AAACGAAAGAAACGCC", "AAACGAAAGAAAGCAG", "AAACGAAAGAAATGGG", "AAACGAAAGAACAGGA"]
        r1s, r2s, cbs = [], [], []
        for bc in bcs_raw:
            cb_seq = "CAGACGCG" + bc.translate(rc_tbl)[::-1]
            # Two strong open chromatin peaks on chr1 (around 20kb and 60kb)
            for pos in (20_000, 60_000):
                for _ in range(55):
                    s = pos + int(rng.integers(-80, 100))
                    fl = int(rng.integers(80, 130))
                    seg = c1[s : s + fl]
                    r1s.append(seg[:50])
                    r2s.append(seg[-50:].translate(rc_tbl)[::-1])
                    cbs.append(cb_seq)
            # Uniform nuclear background
            for _ in range(80):
                s = int(rng.integers(300, len(c1) - 400))
                seg = c1[s : s + 180]
                r1s.append(seg[:50])
                r2s.append(seg[-50:].translate(rc_tbl)[::-1])
                cbs.append(cb_seq)
            for _ in range(50):
                s = int(rng.integers(300, len(c2) - 400))
                seg = c2[s : s + 180]
                r1s.append(seg[:50])
                r2s.append(seg[-50:].translate(rc_tbl)[::-1])
                cbs.append(cb_seq)
            # Mitochondrial reads (~10-15%)
            for _ in range(30):
                s = int(rng.integers(200, len(cm) - 300))
                seg = cm[s : s + 110]
                r1s.append(seg[:50])
                r2s.append(seg[-50:].translate(rc_tbl)[::-1])
                cbs.append(cb_seq)

        p1 = _write_fq_gz(td / "r1.fq.gz", r1s)
        p2 = _write_fq_gz(td / "r2.fq.gz", r2s)
        pc = _write_fq_gz(td / "cb.fq.gz", cbs)
        frag_gz = td / "fragments.tsv.gz"
        aln_meta = intaglio.align_fastqs(p1, p2, idx, cb=pc, out_fragments=frag_gz, threads=2)
        tbi_path = Path(str(frag_gz) + ".tbi")
        assert frag_gz.exists() and _is_gzip(frag_gz), "Aligned fragments.tsv.gz is not valid gzip/BGZF"
        assert tbi_path.exists() and _is_gzip(tbi_path), "Companion .tbi missing or not BGZF"

        tabix_fetched = None
        if _has_pkg("pysam"):
            import pysam
            with pysam.TabixFile(str(frag_gz)) as tbx:
                tabix_fetched = len(list(tbx.fetch("chr1", 19_500, 20_500)))
            assert tabix_fetched > 50, f"Unexpectedly few Tabix-fetched fragments: {tabix_fetched}"

        summary["checks"]["fastq_align_and_tabix"] = {
            "passed": True,
            "n_contigs": int(idx_meta.get("n_contigs", 0)),
            "unique_fragments": int(aln_meta["unique_fragments"]),
            "barcode_suffix": aln_meta.get("barcode_suffix", ""),
            "tbi_verified_pysam_hits": tabix_fetched,
        }

        # 3. Fragment ingestion, cell QC, element calling & narrowPeak(.gz) compliance
        use_fasta = fa if _has_pkg("pyfaidx") else None
        tss_df = pd.DataFrame({"chrom": ["chr1", "chr1"], "tss": [20_000, 60_000], "gene_name": ["GENE1", "GENE2"]})
        bcs_10x = [f"{b}-1" for b in bcs_raw]
        ds = intaglio.ingest_fragments(
            frag_gz, bcs_10x, cs, fasta_path=use_fasta, min_leaf_count=1, tss_df=tss_df
        )
        np_plain = td / "elements.narrowPeak"
        np_gz = td / "elements.narrowPeak.gz"
        el = intaglio.call_accessible_elements(ds, alpha=0.05, out_narrowpeak=np_plain)
        intaglio.export_narrowpeak(el, np_gz, chrom_order=ds.chroms)
        v_plain = _validate_narrowpeak(np_plain, cs)
        v_gz = _validate_narrowpeak(np_gz, cs)
        assert v_plain["n_peaks"] >= 2 and v_gz["n_peaks"] == v_plain["n_peaks"] and v_gz["is_gzip"]

        qc = intaglio.compute_cell_qc(ds, tss_df=tss_df, elements_df=el)
        assert float(qc["mito_fraction"].mean()) > 0.05
        assert float(qc["tss_enrichment"].mean()) > 3.0
        assert float(qc["frip"].mean()) > 0.3

        summary["checks"]["elements_narrowpeak_and_qc"] = {
            "passed": True,
            "fasta_backed": use_fasta is not None,
            "n_sig_elements": int(el["significant"].sum()),
            "narrowpeak_gz_verified": bool(v_gz["is_gzip"]),
            "mean_mito_fraction": round(float(qc["mito_fraction"].mean()), 4),
            "mean_tss_enrichment": round(float(qc["tss_enrichment"].mean()), 2),
            "mean_frip": round(float(qc["frip"].mean()), 4),
        }

        # 4. Synthetic naked-DNA negative control (0 false elements)
        nk_frag = td / "naked.tsv.gz"
        with gzip.open(nk_frag, "wt", encoding="ascii") as fh:
            for i in range(2500):
                s = int(rng.integers(50, len(c1) - 350))
                fl = int(rng.integers(60, 260))
                fh.write(f"chr1\t{s}\t{s + fl}\t{bcs_10x[i % 4]}\t1\n")
            for i in range(1500):
                s = int(rng.integers(50, len(c2) - 350))
                fl = int(rng.integers(60, 260))
                fh.write(f"chr2\t{s}\t{s + fl}\t{bcs_10x[i % 4]}\t1\n")
        ds_nk = intaglio.ingest_fragments(nk_frag, bcs_10x, cs, fasta_path=use_fasta, min_leaf_count=1)
        el_nk = intaglio.call_accessible_elements(ds_nk, alpha=0.05)
        n_nk_fp = int(el_nk["significant"].sum()) if len(el_nk) else 0
        assert n_nk_fp == 0, f"Expected 0 naked-DNA false elements, got {n_nk_fp}"
        summary["checks"]["naked_dna_control"] = {
            "passed": True,
            "has_nucleosome_periodicity": bool(ds_nk.physics.has_nucleosome_periodicity),
            "false_elements": n_nk_fp,
        }

        # 5. Planted 3-state spectral embedding + zero-drift transform() + save/load + DA
        n_c, n_f = 300, 900
        labels = np.repeat(np.arange(3), n_c // 3)
        rate = np.full((n_c, n_f), 0.08, dtype=np.float64)
        for k in range(3):
            rate[labels == k, k * 150 : (k + 1) * 150] = 0.90
        rate *= rng.lognormal(0.0, 0.35, size=(n_c, 1))
        X_sig = sp.csr_matrix(rng.poisson(rate).astype(np.float32))
        ds_sig = intaglio.from_tile_matrix(
            X_sig, ["chr1"] * n_f, np.arange(n_f) * 512, np.full(n_f, 512, np.int32), min_leaf_count=1
        )
        emb = intaglio.fit_embedding(ds_sig, seed=0)
        assert emb.k_star >= 2, f"Expected k_star >= 2 on 3-state manifold, got {emb.k_star}"
        Z_before = emb.embedding.copy()
        Z_proj = emb.transform(ds_sig.X_leaf[:10])
        assert np.max(np.abs(emb.embedding - Z_before)) == 0.0, "Reference embedding moved during transform()"
        model_dir = td / "saved_model"
        emb.save(model_dir)
        emb_loaded = intaglio.IntaglioEmbedding.load(model_dir)
        Z_proj2 = emb_loaded.transform(ds_sig.X_leaf[:10])
        assert float(np.max(np.abs(Z_proj - Z_proj2))) < 1e-4

        donors = np.tile(np.array(["D0", "D1", "D2"]), n_c // 3)
        da_sig = intaglio.differential_accessibility(
            ds_sig, labels == 0, labels != 0, donor_labels=donors, alpha=0.05, seed=0
        )
        tp_found = int(da_sig.loc[da_sig["start"] < 150 * 512, "significant"].sum())
        assert tp_found > 100, f"Expected >100 planted DA hits, got {tp_found}"
        summary["checks"]["embedding_transform_and_da"] = {
            "passed": True,
            "k_star": int(emb.k_star),
            "ref_drift_on_transform": 0.0,
            "planted_da_tp_found": tp_found,
        }

        # 6. Mandatory null calibration: depth-gradient Poisson + binary 0/1 + role-swap + structureless
        d_vec = rng.lognormal(0.0, 0.7, 400)
        f_vec = rng.lognormal(0.0, 0.8, 1000)
        lam = np.outer(d_vec, f_vec)
        lam *= 0.25 / lam.mean()
        X_null = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
        ds_null = intaglio.from_tile_matrix(
            X_null, ["chr1"] * 1000, np.arange(1000) * 512, np.full(1000, 512, np.int32), min_leaf_count=1
        )
        e_null = intaglio.fit_embedding(ds_null, seed=0)
        rs = np.asarray(ds_null.X_leaf.sum(1)).ravel()
        ga = rs >= np.median(rs)
        da_p = intaglio.differential_accessibility(ds_null, ga, ~ga, alpha=0.05, seed=0)
        da_p_sw = intaglio.differential_accessibility(ds_null, ~ga, ga, alpha=0.05, seed=0)
        ds_bin = intaglio.from_tile_matrix(
            (X_null > 0).astype(np.float32), ["chr1"] * 1000, np.arange(1000) * 512, np.full(1000, 512, np.int32), min_leaf_count=1
        )
        rs_b = np.asarray(ds_bin.X_leaf.sum(1)).ravel()
        da_b = intaglio.differential_accessibility(ds_bin, rs_b >= np.median(rs_b), rs_b < np.median(rs_b), alpha=0.05, seed=0)

        swap_flips = int(np.sum(da_p["significant"].to_numpy() != da_p_sw["significant"].to_numpy()))
        assert e_null.k_star == 0
        assert int(da_p["significant"].sum()) == 0
        assert int(da_b["significant"].sum()) == 0
        assert swap_flips == 0
        summary["checks"]["null_calibration"] = {
            "passed": True,
            "poisson_k_star": int(e_null.k_star),
            "poisson_da_fp": int(da_p["significant"].sum()),
            "binary01_da_fp": int(da_b["significant"].sum()),
            "role_swap_flips": swap_flips,
        }

        # 7. Optional extras verification (FASTA footprinting + tracks + bigWig + AnnData)
        opt: Dict[str, Any] = {}
        if _has_pkg("pyfaidx"):
            meme = td / "ctcf.meme"
            meme.write_text(
                "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
                "MOTIF MA0139.1 CTCF\nletter-probability matrix: alength= 4 w= 13 nsites= 20 E= 0\n"
                + "".join(
                    "0.91 0.03 0.03 0.03\n" if ch == "A" else
                    "0.03 0.91 0.03 0.03\n" if ch == "C" else
                    "0.03 0.03 0.91 0.03\n" if ch == "G" else
                    "0.03 0.03 0.03 0.91\n"
                    for ch in motif_seq
                ),
                encoding="ascii",
            )
            tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=fa)
            motifs = intaglio.parse_meme_motifs(meme)
            fp_dir = td / "fp"
            sites, tf_sum = intaglio.footprint_tfs(ds, tn5, motifs=motifs, alpha=0.05, out_dir=fp_dir)
            tracks = intaglio.export_tn5_tracks(ds, tn5, td / "tracks" / "demo", write_bigwig=True, sites_df=sites)
            bw_ok = None
            if _has_pkg("pyBigWig") and "corrected_bigwig" in tracks:
                import pyBigWig
                with pyBigWig.open(tracks["corrected_bigwig"]) as bw:
                    bw_ok = bw.header()["version"] == 4 and bw.header()["nBasesCovered"] > 0
                assert bw_ok
            opt["footprinting_and_tracks"] = {
                "passed": True,
                "n_sites": int(len(sites)),
                "n_tfs": int(len(tf_sum)),
                "pybigwig_verified": bw_ok,
            }
        else:
            opt["footprinting_and_tracks"] = {"skipped": "pyfaidx not installed (install intaglio-atac[fasta])"}

        if _has_pkg("anndata"):
            h5 = td / "demo.h5ad"
            intaglio.to_anndata(ds, elements_df=el, path=h5)
            ds_rt = intaglio.from_anndata(h5, min_leaf_count=1)
            assert ds_rt.X_leaf.shape == ds.X_leaf.shape
            opt["anndata_roundtrip"] = {"passed": True, "shape": list(ds_rt.X_leaf.shape)}
        else:
            opt["anndata_roundtrip"] = {"skipped": "anndata not installed (install intaglio-atac[anndata])"}

        summary["checks"]["optional_extras"] = opt

    summary["total_wall_s"] = round(time.perf_counter() - t0, 2)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-contained public reproduction script for INTAGLIO.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path.")
    args = ap.parse_args()

    res = run_all()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"INTAGLIO v{res['intaglio_version']} public verification (wall={res['total_wall_s']}s)")
    print("| Check | Status | Details |")
    print("| --- | --- | --- |")
    for name, info in res["checks"].items():
        if name == "optional_extras":
            for k, v in info.items():
                st = "PASS" if v.get("passed") else "SKIP"
                print(f"| optional:{k} | {st} | {v} |")
        else:
            st = "PASS" if info.get("passed") else "FAIL"
            det = {k: v for k, v in info.items() if k != "passed"}
            print(f"| {name} | {st} | {det} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
