# INTAGLIO

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

INTAGLIO is a single-cell and bulk ATAC-seq analysis library that goes from raw FASTQ reads or fragment files to embeddings, open chromatin regions, differential accessibility, transcription factor footprints, and enhancer-to-gene links without calling peaks first or tuning parameters.

![Single-cell chromatin embedding and depth invariance](figures/fig1_embedding_depth_invariance.png)

## Why use INTAGLIO

- **No peak calling or manual rank choice:** INTAGLIO counts fragments on fixed 256-base-pair tiles, removes sequencing depth and GC bias, and chooses the number of latent dimensions automatically against a null spectrum.
- **Depth-invariant embeddings and online projection:** Shallow and deep cells of the same type mix evenly rather than splitting by library size, and new cells project onto a saved model without moving the reference cells.
- **Calibrated open-chromatin and differential calling:** Open chromatin calling adapts to per-chromosome copy number and ignores short mitochondrial fragments, while differential accessibility finds substantially more true differences in small groups with fewer than half a percent of wrong directions.
- **Sequence-deconvolved footprinting and native FASTQ alignment:** A 21-base-pair Tn5 cleavage model separates physical transcription factor binding from cutting bias, and a built-in native aligner maps paired FASTQ reads directly to fragments with far less memory than `chromap`.
- **Standard and Panbiota file formats:** Stream 10x fragment files, BAM files, FASTQ reads, AnnData `.h5ad` matrices, or zero-dependency `.pbx` cell files (local paths or HTTP range URLs) on CPU or NVIDIA GPUs.

## Installation

Prebuilt Linux and macOS wheels bundle the native C++20/OpenMP engine and require no GPU.

```bash
pip install intaglio-atac

# Optional extras for reference FASTA footprinting, AnnData, fast CPU search, and GRN export
pip install "intaglio-atac[fasta,anndata,ann,grn]"
```

## Quick start

```python
import intaglio

# 1. Ingest raw 10x fragments (or align FASTQ files, or load BAM, AnnData, or .pbx)
model = intaglio.Intaglio(device="auto")
ds = model.ingest(
    frag_path="atac_fragments.tsv.gz",
    barcodes=barcodes,
    chrom_sizes="hg38.chrom.sizes",
    fasta_path="hg38.fa",
)
# Also supported: intaglio.from_fastqs(...), intaglio.from_bam(..., tn5_shift=False),
# intaglio.from_cram(...) (deduplicate=True by default; pass tn5_shift=True for +4/-5 shift),
# intaglio.from_anndata("atlas.h5ad"), and intaglio.from_pbx("atlas.pbx")

# 2. Automatic-rank spectral embedding and online projection for unseen cells
emb = model.fit_embedding()
Z = emb.embedding
Z_new = emb.transform(X_unseen)
emb.save("pbmc_intaglio_model")

# 3. Open chromatin regions, gene activity, and differential accessibility
elements = model.call_elements(alpha=0.05)
gene_act, gene_names = model.gene_activity(tss_df)
da = model.differential_accessibility(
    group_a=(cell_types == "pDC"),
    donor_labels=donors,  # pass donor labels whenever cells come from multiple donors
    alpha=0.05,
)
sig_da = da[da["significant"]]

# 4. Transcription factor footprints and enhancer-to-gene links
model.fit_tn5_bias()
motifs = intaglio.parse_meme_motifs("JASPAR2024_CORE_vertebrates.meme")
sites, tf_summary = model.footprint(motifs)
links = model.link_genes(tss_df, rna_counts=X_rna, rna_gene_names=gene_names)
```

## Headline benchmarks

![Differential accessibility recall across blood, marrow donors, and four species](figures/fig5_places_that_differ_found.png)

![Differential accessibility direction accuracy and null calibration](figures/fig6_places_that_differ_false.png)

| Task | INTAGLIO | Baseline | Takeaway |
| --- | --- | --- | --- |
| Open chromatin (ENCODE K562 / GM12878 F1) | 0.69 / 0.87 | MACS3: 0.58 / 0.77 | Higher accuracy with 14 calls across all 22 autosomes on chromatin-free DNA |
| TF footprinting (ENCODE K562 / GM12878 AUROC) | 0.81 / 0.82 | TOBIAS: 0.70–0.76 | Higher binding accuracy (78% / 68% precision) and 15–21x faster on CPU |
| Differential accessibility (25 cells / 3 donors) | 78% / 41% found | SnapATAC2: 10% / edgeR: 1% | Higher sensitivity with under 0.5% wrong directions |
| Native FASTQ alignment (multi-species SRA) | 0.7–3.9 GB RAM | chromap: 14.6–20.2 GB | 5–21x less memory and 1.6–3.7x faster |

Reproduce the negative-control suite in under a minute with `python3 benchmarks/reproduce.py --quick`, or download and run the public ENCODE benchmarks with `python3 benchmarks/reproduce.py --all --data-dir ./data`.

## How it works

INTAGLIO represents chromatin accessibility as sparse counts over fixed 256-base-pair tiles instead of pre-called peaks. For embeddings, it estimates the expected count for each cell and tile from sequencing depth and GC content, forms a split-fragment similarity matrix whose noise edge is known directly from the data, and keeps only the eigenvectors that rise above that edge. On top of this representation, INTAGLIO calls open chromatin using per-chromosome variance-component dosage projection, tests differential accessibility with a donor-aware empirical-Bayes model, scores transcription factor binding with a 21-base-pair Tn5 cleavage model and matched-mate likelihoods, and links enhancers to target genes with distance-weighted empirical false discovery control.

## Honest limitations

- **Motif families:** Sequence-based footprinting detects physical binding at shared motif consensuses, so related factors within one family can co-activate at the same bound sites.
- **Multi-donor studies:** Always pass `donor_labels` to `differential_accessibility()` when cells come from multiple donors; omitting them treats cells from the same donor as independent replicates.
- **FASTA requirement:** Reference-backed footprinting uses `pyfaidx`, which is included in `pip install "intaglio-atac[fasta]"`.

## Citation and license

Full version-by-version notes live in [`CHANGELOG.md`](CHANGELOG.md) and on [GitHub Releases](https://github.com/openevidence/intaglio/releases).

```bibtex
@software{tarashansky2026intaglio,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {INTAGLIO: Zero-tuning, peak-free single-cell ATAC-seq chromatin accessibility, Tn5-deconvolved TF footprinting, and cis-regulatory linking},
  year    = {2026},
  url     = {https://github.com/openevidence/intaglio},
  note    = {Corresponding author: OpenEvidence}
}
```

See also [`CITATION.cff`](CITATION.cff). Released under the MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence ([`LICENSE`](LICENSE)).
