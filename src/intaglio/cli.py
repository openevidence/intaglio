"""Command-line interface (`intaglio`) for nf-core/atacseq, Snakemake, and Nextflow pipelines."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd


def _validate_alpha(alpha: float) -> float:
    val = float(alpha)
    if not (math.isfinite(val) and 0.0 < val < 1.0):
        raise ValueError(f"--alpha must be a finite float strictly in (0, 1); got {alpha!r}.")
    return val


def _read_barcodes_file(path: Optional[str]) -> Optional[List[str]]:
    if path is None:
        return None
    p = Path(path)
    opener = gzip.open if str(p).lower().endswith(".gz") else open
    bcs: List[str] = []
    with opener(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s and not s.startswith("#"):
                bcs.append(s.split("\t")[0])
    return bcs


def _discover_fragment_barcodes(frag_path: str) -> List[str]:
    p = Path(frag_path)
    opener = gzip.open if str(p).lower().endswith(".gz") else open
    seen: set[str] = set()
    with opener(p, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 4:
                seen.add(parts[3])
    return sorted(seen)


def _load_elements_bed_or_tsv(path: str) -> pd.DataFrame:
    """Parse narrowPeak/BED/elements TSV cleanly, tolerating 0-peak empty files and UCSC/comment headers."""
    p = Path(path)
    opener = gzip.open if str(p).lower().endswith(".gz") else open
    rows: List[tuple[str, int, int]] = []
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        header_cols: Optional[List[str]] = None
        for raw in fh:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            low = s.lower()
            if low.startswith(("track ", "track\t", "browser ", "browser\t")):
                continue
            parts = s.split("\t")
            if header_cols is None and len(parts) >= 3 and {"chrom", "start", "end"}.issubset({x.strip() for x in parts}):
                header_cols = [x.strip() for x in parts]
                continue
            if header_cols is not None:
                c_i = header_cols.index("chrom")
                s_i = header_cols.index("start")
                e_i = header_cols.index("end")
                if len(parts) > max(c_i, s_i, e_i):
                    rows.append((parts[c_i], int(parts[s_i]), int(parts[e_i])))
            else:
                if len(parts) < 3:
                    raise ValueError(f"Malformed BED/elements line in {path!r}: expected >=3 tab-separated columns.")
                rows.append((parts[0], int(parts[1]), int(parts[2])))
    if not rows:
        return pd.DataFrame(columns=["chrom", "start", "end"])
    return pd.DataFrame(rows, columns=["chrom", "start", "end"])


def _ingest_from_args(args: argparse.Namespace):
    import intaglio

    sources = [
        name for name in ("fragments", "bam", "cram", "anndata", "pbx")
        if getattr(args, name, None)
    ]
    if len(sources) == 0:
        raise ValueError("Specify one input source: --fragments, --bam, --cram, --anndata, or --pbx.")
    if len(sources) > 1:
        raise ValueError(f"Input sources are mutually exclusive; got {', '.join('--' + s for s in sources)}.")

    if getattr(args, "pbx", None):
        return intaglio.from_pbx(args.pbx, min_leaf_count=args.min_leaf_count)
    if getattr(args, "anndata", None):
        return intaglio.from_anndata(args.anndata)

    if not getattr(args, "chrom_sizes", None):
        raise ValueError("--chrom-sizes is required for fragments/BAM/CRAM inputs.")
    cs = intaglio.load_chrom_sizes(args.chrom_sizes, canonical_only=not getattr(args, "all_chroms", False))
    bcs = _read_barcodes_file(getattr(args, "barcodes", None))
    fasta = getattr(args, "fasta", None)
    tss_df = intaglio.load_tss_table(args.tss) if getattr(args, "tss", None) else None

    if getattr(args, "cram", None):
        tag = None if str(args.barcode_tag).lower() == "none" else args.barcode_tag
        return intaglio.from_cram(
            args.cram, cs, reference_fasta=fasta, barcode_tag=tag, barcodes=bcs,
            fasta_path=fasta, min_mapq=args.min_mapq, min_leaf_count=args.min_leaf_count,
            tn5_shift=bool(getattr(args, "tn5_shift", False)),
            deduplicate=not getattr(args, "no_dedup", False),
            tss_df=tss_df,
        )
    if getattr(args, "bam", None):
        tag = None if str(args.barcode_tag).lower() == "none" else args.barcode_tag
        return intaglio.from_bam(
            args.bam, cs, barcode_tag=tag, barcodes=bcs,
            fasta_path=fasta, min_mapq=args.min_mapq, min_leaf_count=args.min_leaf_count,
            tn5_shift=bool(getattr(args, "tn5_shift", False)),
            deduplicate=not getattr(args, "no_dedup", False),
            tss_df=tss_df,
        )
    if bcs is None:
        bcs = _discover_fragment_barcodes(args.fragments)
    return intaglio.ingest_fragments(
        args.fragments, bcs, cs, fasta_path=fasta, min_leaf_count=args.min_leaf_count, tss_df=tss_df,
    )


def _cmd_build_index(args: argparse.Namespace) -> int:
    import intaglio
    if str(args.out) == "-":
        raise ValueError("build-index writes a binary .iidx file and cannot stream to '-' (stdout).")
    meta = intaglio.build_index(args.fasta, args.out, k=args.k, threads=args.threads)
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_align(args: argparse.Namespace) -> int:
    import intaglio
    r1 = args.r1 if len(args.r1) > 1 else args.r1[0]
    r2 = (args.r2 if len(args.r2) > 1 else args.r2[0]) if args.r2 else None
    cb = (args.cb if len(args.cb) > 1 else args.cb[0]) if args.cb else None
    wl = None if str(args.whitelist).lower() == "none" else args.whitelist
    to_stdout = (str(args.out) == "-")
    if to_stdout and args.snp_bed is not None and args.save_snp_pileup is None:
        raise ValueError("--snp-bed with --out - requires explicit --save-snp-pileup <path>.")
    tmp_dir: Optional[str] = None
    out_target = args.out
    if to_stdout:
        tmp_dir = tempfile.mkdtemp(prefix="intaglio_align_stdout_")
        out_target = os.path.join(tmp_dir, "fragments.tsv")
    try:
        meta = intaglio.align_fastqs(
            r1=r1,
            r2=r2,
            index_path=args.index,
            cb=cb,
            out_fragments=out_target,
            whitelist=wl,
            min_mapq=args.min_mapq,
            max_insert=args.max_insert,
            tn5_shift=not args.no_tn5_shift,
            exclude_organelle=args.exclude_organelle,
            strict_barcode_qc=args.strict_barcode_qc,
            barcode_suffix=args.barcode_suffix,
            threads=args.threads,
            save_chrm_pileup=args.save_chrm_pileup,
            snp_bed=args.snp_bed,
            save_snp_pileup=args.save_snp_pileup,
            sidecar_min_mapq=args.sidecar_min_mapq,
            sidecar_min_baseq=args.sidecar_min_baseq,
        )
        if to_stdout:
            with open(out_target, "rb") as src:
                shutil.copyfileobj(src, sys.stdout.buffer)
            sys.stdout.buffer.flush()
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    out_meta = {k: v for k, v in meta.items() if k != "len_hist"}
    if to_stdout:
        out_meta["out_fragments"] = "-"
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_json).write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    summary_payload = {
        "out_fragments": out_meta.get("out_fragments"),
        "out_fragments_tbi": out_meta.get("out_fragments_tbi"),
        "unique_fragments": out_meta.get("unique_fragments"),
        "n_unique_barcodes": out_meta.get("n_unique_barcodes"),
        "mapping_rate": out_meta.get("mapping_rate"),
        "dup_rate": out_meta.get("dup_rate"),
    }
    if out_meta.get("chrm_pileup_path"):
        summary_payload["chrm_pileup_path"] = out_meta["chrm_pileup_path"]
        summary_payload["chrm_pileup_entries"] = out_meta.get("chrm_pileup_entries", 0)
    if out_meta.get("snp_pileup_path"):
        summary_payload["snp_pileup_path"] = out_meta["snp_pileup_path"]
        summary_payload["snp_pileup_entries"] = out_meta.get("snp_pileup_entries", 0)
    print(json.dumps(summary_payload, indent=2), file=sys.stderr if to_stdout else sys.stdout)
    return 0


def _cmd_call_elements(args: argparse.Namespace) -> int:
    import intaglio
    alpha = _validate_alpha(args.alpha)
    ds = _ingest_from_args(args)
    to_stdout = (str(args.out) == "-")
    df = intaglio.call_accessible_elements(ds, alpha=alpha, out_narrowpeak=args.out)
    if args.out_tsv:
        p = Path(args.out_tsv)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, sep="\t", index=False)
    print(
        json.dumps({
            "n_elements_total": int(len(df)),
            "n_elements_significant": int(df["significant"].sum()) if "significant" in df.columns else int(len(df)),
            "out_narrowpeak": str(args.out),
        }, indent=2),
        file=sys.stderr if to_stdout else sys.stdout,
    )
    return 0


def _cmd_qc(args: argparse.Namespace) -> int:
    import intaglio
    ds = _ingest_from_args(args)
    tss_df = intaglio.load_tss_table(args.tss) if args.tss else None
    elements_df = _load_elements_bed_or_tsv(args.elements) if args.elements else None
    qc = intaglio.compute_cell_qc(ds, tss_df=tss_df, elements_df=elements_df)
    to_stdout = (str(args.out) == "-")
    if to_stdout:
        qc.to_csv(sys.stdout, sep="\t")
        sys.stdout.flush()
    else:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        qc.to_csv(out_p, sep="\t")
    print(
        json.dumps({"n_cells": int(len(qc)), "out_qc": str(args.out)}, indent=2),
        file=sys.stderr if to_stdout else sys.stdout,
    )
    return 0


def _cmd_footprint(args: argparse.Namespace) -> int:
    import intaglio
    alpha = _validate_alpha(args.alpha)
    motifs = intaglio.parse_meme_motifs(args.motifs)
    ds = _ingest_from_args(args)
    tn5 = intaglio.fit_tn5_bias_model(ds, fasta_path=args.fasta)
    sites, summary = intaglio.footprint_tfs(ds, tn5, motifs=motifs, alpha=alpha, out_dir=args.out_dir)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    summary.to_csv(od / "tf_summary.tsv", sep="\t", index=False)
    tracks = {}
    if args.tracks_prefix:
        tracks = intaglio.export_tn5_tracks(
            ds, tn5, args.tracks_prefix, write_bigwig=not args.no_bigwig, sites_df=sites
        )
    print(json.dumps({
        "n_sites": int(len(sites)),
        "n_tfs": int(len(summary)),
        "out_dir": str(od),
        "tracks": tracks,
    }, indent=2))
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    import intaglio
    if not args.out_h5ad and not args.out_model:
        raise ValueError("embed requires at least one output path: --out-h5ad and/or --out-model.")
    ds = _ingest_from_args(args)
    emb = intaglio.fit_embedding(ds, device=args.device, compute_knn=True)
    if args.out_model:
        emb.save(args.out_model)
    if args.out_h5ad:
        intaglio.to_anndata(ds, embedding=emb, path=args.out_h5ad)
    print(json.dumps({
        "n_cells": int(emb.embedding.shape[0]),
        "rank": int(emb.embedding.shape[1]),
        "out_h5ad": args.out_h5ad,
        "out_model": args.out_model,
    }, indent=2))
    return 0


def _add_input_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fragments", help="Input fragments.tsv or fragments.tsv.gz")
    p.add_argument("--bam", help="Input paired-end ATAC BAM")
    p.add_argument("--cram", help="Input paired-end ATAC CRAM")
    p.add_argument("--anndata", help="Input .h5ad AnnData file")
    p.add_argument("--pbx", help="Input .pbx Panbiota cell file (local path or HTTP(S) URL)")
    p.add_argument("--chrom-sizes", help="Chromosome sizes TSV file")
    p.add_argument("--barcodes", help="Optional newline-delimited cell barcodes file (.txt or .txt.gz)")
    p.add_argument("--barcode-tag", default="CB", help="BAM/CRAM cell barcode tag (default: CB; use 'none' for bulk)")
    p.add_argument("--fasta", help="Reference genome FASTA")
    p.add_argument("--tss", help="Optional TSS TSV or GTF/GTF.gz table")
    p.add_argument("--min-mapq", type=int, default=30, help="Minimum MAPQ for BAM/CRAM (default: 30)")
    p.add_argument("--min-leaf-count", type=int, default=1, help="Minimum fragment count per active tile (default: 1)")
    p.add_argument("--tn5-shift", action="store_true", help="Apply canonical +4/-5 Tn5 shift on BAM/CRAM (default: off)")
    p.add_argument("--no-dedup", action="store_true", help="Disable PCR deduplication for BAM/CRAM")
    p.add_argument("--all-chroms", action="store_true", help="Include non-canonical scaffolds from chrom.sizes")


def build_parser() -> argparse.ArgumentParser:
    import intaglio

    parser = argparse.ArgumentParser(
        prog="intaglio",
        description="INTAGLIO: Zero-tuning, peak-free scATAC-seq, Multiome & bulk ATAC-seq CLI",
    )
    parser.add_argument("--version", action="version", version=f"intaglio {intaglio.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("build-index", help="Build a memory-mapped .iidx genome index from FASTA")
    p_idx.add_argument("--fasta", required=True, help="Input reference FASTA or FASTA.gz")
    p_idx.add_argument("-o", "--out", required=True, help="Output .iidx index path")
    p_idx.add_argument("--k", type=int, default=None, help="Optional syncmer k override")
    p_idx.add_argument("--threads", type=int, default=0, help="Number of CPU threads (0 = all)")
    p_idx.set_defaults(func=_cmd_build_index)

    p_aln = sub.add_parser("align", help="Align paired-end ATAC FASTQs directly to tabix-indexed fragments.tsv.gz")
    p_aln.add_argument("--index", required=True, help="Genome .iidx index path")
    p_aln.add_argument("--r1", required=True, nargs="+", help="Read 1 FASTQ(s) (or all 2/3/4 unordered FASTQs if --r2 omitted)")
    p_aln.add_argument("--r2", nargs="+", default=None, help="Read 2 FASTQ(s)")
    p_aln.add_argument("--cb", nargs="+", default=None, help="Cell barcode FASTQ(s)")
    p_aln.add_argument("-o", "--out", required=True, help="Output fragments.tsv.gz, .tsv, or '-' for stdout")
    p_aln.add_argument("--whitelist", default="auto", help="Barcode whitelist ('auto', 'none', or path)")
    p_aln.add_argument("--barcode-suffix", default="auto", help="GEM-well barcode suffix ('auto' -> '-1' for 10x, '' for bare)")
    p_aln.add_argument("--min-mapq", type=int, default=30, help="Minimum MAPQ (default: 30)")
    p_aln.add_argument("--max-insert", type=int, default=2000, help="Maximum insert size (default: 2000)")
    p_aln.add_argument("--no-tn5-shift", action="store_true", help="Disable +4/-5 Tn5 shift")
    p_aln.add_argument("--exclude-organelle", action="store_true", help="Exclude mitochondrial/organelle fragments")
    p_aln.add_argument("--strict-barcode-qc", action="store_true", help="Fail on truncated (<12 bp) barcodes")
    p_aln.add_argument("--threads", type=int, default=0, help="Number of CPU threads (0 = all)")
    p_aln.add_argument("--metrics-json", default=None, help="Optional JSON path for alignment summary metrics")
    p_aln.add_argument("--save-chrm-pileup", default=None, help="Optional path (.zst/.npz/.parquet) to save opt-in per-barcode chrM/plastid strand-aware base pileup sidecar")
    p_aln.add_argument("--snp-bed", default=None, help="Optional BED of common heterozygous SNP sites for per-barcode ref/alt allele tally")
    p_aln.add_argument("--save-snp-pileup", default=None, help="Optional output path (.zst/.npz/.parquet) for --snp-bed ref/alt allele tally sidecar")
    p_aln.add_argument("--sidecar-min-mapq", type=int, default=20, help="Minimum MAPQ for sidecar base tallies (default: 20)")
    p_aln.add_argument("--sidecar-min-baseq", type=int, default=20, help="Minimum base quality for sidecar base tallies (default: 20)")
    p_aln.set_defaults(func=_cmd_align)

    p_el = sub.add_parser("call-elements", help="Call accessible chromatin elements and export ENCODE narrowPeak")
    _add_input_args(p_el)
    p_el.add_argument("--alpha", type=float, default=0.05, help="FDR threshold in (0, 1) (default: 0.05)")
    p_el.add_argument("-o", "--out", required=True, help="Output ENCODE 10-column .narrowPeak, .narrowPeak.gz, or '-' for stdout")
    p_el.add_argument("--out-tsv", default=None, help="Optional full statistics TSV output")
    p_el.set_defaults(func=_cmd_call_elements)

    p_qc = sub.add_parser("qc", help="Compute scATAC cell QC (n_frags, mito_fraction, nucleosome_signal, tss_enrichment, frip)")
    _add_input_args(p_qc)
    p_qc.add_argument("--elements", default=None, help="Optional elements TSV or narrowPeak/BED for FRiP")
    p_qc.add_argument("-o", "--out", required=True, help="Output cell QC TSV path, or '-' for stdout")
    p_qc.set_defaults(func=_cmd_qc)

    p_fp = sub.add_parser("footprint", help="Run Tn5-deconvolved TF footprinting and export TOBIAS BED + bedGraph/bigWig tracks")
    _add_input_args(p_fp)
    p_fp.add_argument("--motifs", required=True, help="Input MEME motif file")
    p_fp.add_argument("--alpha", type=float, default=0.05, help="FDR threshold in (0, 1) (default: 0.05)")
    p_fp.add_argument("--out-dir", required=True, help="Output directory for sites TSV, *_bound.bed, *_unbound.bed, tf_summary.tsv")
    p_fp.add_argument("--tracks-prefix", default=None, help="Optional output prefix for Tn5-corrected bedGraph & bigWig tracks")
    p_fp.add_argument("--no-bigwig", action="store_true", help="Write bedGraph tracks only (skip .bw)")
    p_fp.set_defaults(func=_cmd_footprint)

    p_emb = sub.add_parser("embed", help="Fit automatic-rank spectral chromatin embedding and export AnnData (.h5ad)")
    _add_input_args(p_emb)
    p_emb.add_argument("--device", default="auto", help="Compute device ('auto', 'cpu', 'cuda')")
    p_emb.add_argument("--out-h5ad", default=None, help="Output AnnData .h5ad path")
    p_emb.add_argument("--out-model", default=None, help="Optional directory to save IntaglioEmbedding model")
    p_emb.set_defaults(func=_cmd_embed)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        sys.stderr.write(f"intaglio error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
