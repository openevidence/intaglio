"""Mutant-proof regression tests for all 6 verified P0 workflow blockers (IN-01 .. IN-06)."""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import intaglio
from intaglio.aligner import _default_whitelists, align_fastqs, build_index, from_fastqs


_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _rc(s: str) -> str:
    return s.translate(_RC_TRANS)[::-1]


def _load_wl_sample(which: str, n: int = 20) -> list[str]:
    import struct
    pairs = dict(_default_whitelists())
    raw = gzip.decompress(Path(pairs[which]).read_bytes())
    magic, klen, n_bc = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"IWL1" and klen == 16
    pos, prev, out = 12, 0, []
    bases = "ACGT"
    step = max(1, n_bc // n)
    for i in range(n_bc):
        d, sh = 0, 0
        while True:
            b = raw[pos]; pos += 1
            d |= (b & 0x7F) << sh
            if not (b & 0x80):
                break
            sh += 7
        prev += d
        if i % step == 0 and len(out) < n:
            out.append("".join(bases[(prev >> (2 * (15 - j))) & 3] for j in range(16)))
    return out


def _write_fq(path: Path, seqs: list[str], gz: bool = True) -> Path:
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="ascii") as fh:
        for i, s in enumerate(seqs):
            fh.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")
    return path


def _make_genome(tmp_path: Path, seed: int = 701) -> tuple[Path, dict[str, str]]:
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    c1 = "".join(bases[rng.integers(0, 4, size=100_000)])
    c2 = "".join(bases[rng.integers(0, 4, size=80_000)])
    cm = "".join(bases[rng.integers(0, 4, size=16_569)])
    fa = tmp_path / "ref.fa"
    with open(fa, "w", encoding="ascii") as fh:
        fh.write(f">chr1\n{c1}\n>chr2\n{c2}\n>chrM\n{cm}\n")
    return fa, {"chr1": c1, "chr2": c2, "chrM": cm}


def test_in01_align_fastqs_tabix_index_and_10x_gem_suffix(tmp_path: Path):
    """IN-01: align_fastqs() emits valid .tbi tabix index and standard 10x -1 barcode suffix."""
    pysam = pytest.importorskip("pysam")
    rng = np.random.default_rng(101)
    fa, seqs = _make_genome(tmp_path, seed=101)
    idx_p = tmp_path / "ref.iidx"
    build_index(fa, idx_p, threads=2)
    arc_bcs = _load_wl_sample("atac_737K-arc-v1", 12)
    rna_barcodes = {f"{b}-1" for b in arc_bcs}

    # Generate >3,000 unique fragments spanning >100 KB uncompressed (>1 BGZF block!) across chr1 & chr2
    r1s, r2s, cbs = [], [], []
    for i in range(3200):
        chrom = "chr1" if i < 2000 else "chr2"
        st = 1000 + (i % 1800) * 40
        flen = int(rng.integers(80, 220))
        frag = seqs[chrom][st : st + flen]
        r1s.append(frag[:50])
        r2s.append(_rc(frag[-50:]))
        cbs.append("CAGACGCG" + _rc(arc_bcs[i % len(arc_bcs)]))

    p1 = _write_fq(tmp_path / "r1.fq.gz", r1s)
    p2 = _write_fq(tmp_path / "r2.fq.gz", r2s)
    pc = _write_fq(tmp_path / "cb.fq.gz", cbs)
    out_frag = tmp_path / "fragments.tsv.gz"

    meta = align_fastqs(p1, p2, idx_p, cb=pc, out_fragments=out_frag, threads=2)
    tbi_path = Path(str(out_frag) + ".tbi")
    assert tbi_path.exists() and tbi_path.stat().st_size > 28
    assert meta.get("out_fragments_tbi") == str(tbi_path)

    # All emitted barcodes match 10x Multiome RNA "-1" barcodes (100% overlap!)
    all_lines = []
    with gzip.open(out_frag, "rt", encoding="ascii") as fh:
        for line in fh:
            all_lines.append(line.rstrip("\n"))
    assert len(all_lines) >= 2800
    emitted_bcs = {ln.split("\t")[3] for ln in all_lines}
    assert emitted_bcs.issubset(rna_barcodes) and len(emitted_bcs) == len(arc_bcs)

    # Tabix random-access queries via htslib/pysam must match linear scan EXACTLY across block boundaries
    with pysam.TabixFile(str(out_frag)) as tf:
        assert list(tf.contigs) == ["chr1", "chr2"]
        for q_chr, q_beg, q_end in [("chr1", 5000, 15000), ("chr1", 50000, 75000), ("chr2", 2000, 30000)]:
            got = list(tf.fetch(q_chr, q_beg, q_end))
            exp = [
                ln for ln in all_lines
                if ln.split("\t")[0] == q_chr and int(ln.split("\t")[2]) > q_beg and int(ln.split("\t")[1]) < q_end
            ]
            assert got == exp and len(got) > 50

    # from_fastqs() must also emit consistent 10x "-1" barcodes
    ds = from_fastqs(p1, p2, idx_p, cb=pc, min_leaf_count=1, threads=2)
    assert set(ds.barcodes.tolist()).issubset(rna_barcodes)

    # Explicit barcode_suffix="" opt-out and "-2" custom GEM well
    out_bare = tmp_path / "bare.tsv.gz"
    align_fastqs(p1, p2, idx_p, cb=pc, out_fragments=out_bare, barcode_suffix="", threads=2)
    with gzip.open(out_bare, "rt", encoding="ascii") as fh:
        bare_bcs = {ln.split("\t")[3] for ln in fh}
    assert bare_bcs.issubset(set(arc_bcs))

    # Empty decoy output must still produce a valid readable empty .tbi
    bases = np.array(list("ACGT"))
    nr1 = _write_fq(tmp_path / "nr1.fq.gz", ["".join(bases[rng.integers(0, 4, 50)]) for _ in range(50)])
    nr2 = _write_fq(tmp_path / "nr2.fq.gz", ["".join(bases[rng.integers(0, 4, 50)]) for _ in range(50)])
    out_empty = tmp_path / "empty.tsv.gz"
    align_fastqs(nr1, nr2, idx_p, out_fragments=out_empty, threads=2)
    assert Path(str(out_empty) + ".tbi").exists()
    with pysam.TabixFile(str(out_empty)) as tf_e:
        assert list(tf_e.contigs) == []

    # B1 regression: >1,024 fragments in the VERY FIRST 16-kb bin (virtual offset 0ULL!) + straddling 16,384
    r1_b1, r2_b1 = [], []
    for i in range(1060):
        st = 1000 + (i % 1024) * 12 if i < 1024 else 16300 + (i - 1024) * 4
        frag = seqs["chr1"][st : st + 140]
        r1_b1.append(frag[:50]); r2_b1.append(_rc(frag[-50:]))
    out_b1 = tmp_path / "b1_first_bin.tsv.gz"
    align_fastqs(_write_fq(tmp_path / "b1_1.fq.gz", r1_b1), _write_fq(tmp_path / "b1_2.fq.gz", r2_b1), idx_p, out_fragments=out_b1, threads=4)
    all_b1 = [ln.rstrip("\n") for ln in gzip.open(out_b1, "rt", encoding="ascii")]
    exp_b1 = [ln for ln in all_b1 if int(ln.split("\t")[2]) > 1000 and int(ln.split("\t")[1]) < 15000]
    with pysam.TabixFile(str(out_b1)) as tf_b1:
        got_b1 = list(tf_b1.fetch("chr1", 1000, 15000))
        assert got_b1 == exp_b1 and len(got_b1) >= 1000


def test_in02_standard_genomics_exporters_narrowpeak_tracks_bedpe_anndata(tmp_path: Path):
    """IN-02: Export narrowPeak, bedGraph/bigWig, TOBIAS bound/unbound BED, BEDPE, and AnnData/MuData."""
    ad = pytest.importorskip("anndata")
    pyBigWig = pytest.importorskip("pyBigWig")
    rng = np.random.default_rng(202)
    fa, seqs = _make_genome(tmp_path, seed=202)

    # Embed a clean CTCF-like consensus inside accessible regions on chr1 & chr2
    ctcf_seq = "CCACTAGGGGGCAG"
    seq1 = list(seqs["chr1"])
    seq2 = list(seqs["chr2"])
    open_loci = [("chr1", 10_000), ("chr1", 30_000), ("chr1", 60_000), ("chr2", 15_000), ("chr2", 45_000)]
    for ch, pos in open_loci:
        arr = seq1 if ch == "chr1" else seq2
        arr[pos : pos + len(ctcf_seq)] = list(ctcf_seq)
    fa2 = tmp_path / "ref_motif.fa"
    fa2.write_text(f">chr1\n{''.join(seq1)}\n>chr2\n{''.join(seq2)}\n")
    chrom_sizes = {"chr1": 100_000, "chr2": 80_000}

    barcodes = [f"CELL{i:02d}-1" for i in range(20)]
    frags = []
    # Rich open regions + sparse closed background
    for ci, bc in enumerate(barcodes):
        for ch, pos in open_loci:
            n_hits = 18 if (ci < 10 or pos != 60_000) else 2
            for _ in range(n_hits):
                s = pos + int(rng.integers(-180, 120))
                e = s + int(rng.integers(70, 140))
                if 0 <= s < e < chrom_sizes[ch]:
                    frags.append((ch, s, e, bc))
        for ch, clen in chrom_sizes.items():
            for _ in range(25):
                s = int(rng.integers(500, clen - 400))
                e = s + int(rng.integers(150, 260))
                frags.append((ch, s, e, bc))
    frags.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    frag_p = tmp_path / "frags.tsv.gz"
    with gzip.open(frag_p, "wt") as fh:
        for ch, s, e, bc in frags:
            fh.write(f"{ch}\t{s}\t{e}\t{bc}\t1\n")

    model = intaglio.Intaglio(device="cpu", seed=0)
    ds = model.ingest(frag_p, barcodes, chrom_sizes, fasta_path=fa2, min_leaf_count=2)
    emb = model.fit_embedding(compute_knn=True)
    elements = model.call_elements(alpha=0.05)
    assert len(elements[elements["significant"]]) >= 2

    # 1. ENCODE 10-column narrowPeak export
    np_path = tmp_path / "elements.narrowPeak"
    intaglio.export_narrowpeak(elements, np_path)
    np_lines = [ln for ln in np_path.read_text().splitlines() if ln.strip()]
    assert len(np_lines) == int(elements["significant"].sum())
    prev_key = None
    for ln in np_lines:
        cols = ln.split("\t")
        assert len(cols) == 10
        ch, s, e, name, sc, strand, sig, pv, qv, pk = cols
        s_i, e_i, sc_i, pk_i = int(s), int(e), int(sc), int(pk)
        assert 0 <= s_i < e_i
        assert 0 <= sc_i <= 1000
        assert strand == "."
        assert np.isfinite(float(sig)) and float(sig) > 0
        assert np.isfinite(float(pv)) and float(pv) >= 0
        assert np.isfinite(float(qv)) and float(qv) >= 0
        assert 0 <= pk_i < (e_i - s_i)
        cur_key = (ch, s_i, e_i)
        if prev_key is not None:
            assert cur_key >= prev_key
        prev_key = cur_key

    # 2. Footprinting: TOBIAS *_bound.bed / *_unbound.bed + Tn5 bedGraph & bigWig tracks
    model.fit_tn5_bias()
    meme_p = tmp_path / "ctcf.meme"
    base_rows = []
    for b in ctcf_seq:
        r = [0.01, 0.01, 0.01, 0.01]
        r["ACGT".index(b)] = 0.97
        base_rows.append(" ".join(f"{x:.4f}" for x in r))
    meme_p.write_text(
        f"MEME version 4\n\nALPHABET= ACGT\n\nMOTIF MA0139.1 CTCF\n"
        f"letter-probability matrix: alength= 4 w= {len(ctcf_seq)}\n"
        + "\n".join(base_rows) + "\n"
    )
    motifs = intaglio.parse_meme_motifs(meme_p)
    fp_dir = tmp_path / "fp_out"
    sites, _ = model.footprint(motifs, out_dir=fp_dir)
    assert (fp_dir / "MA0139.1_bound.bed").exists()
    assert (fp_dir / "MA0139.1_unbound.bed").exists()

    track_prefix = tmp_path / "tracks" / "sample"
    tracks = intaglio.export_tn5_tracks(ds, model.tn5_model, track_prefix, write_bigwig=True, sites_df=sites)
    bg_path = Path(tracks["corrected_bedgraph"])
    bw_path = Path(tracks["corrected_bigwig"])
    assert bg_path.exists() and bg_path.stat().st_size > 0
    assert bw_path.exists() and bw_path.stat().st_size > 0
    with pyBigWig.open(str(bw_path)) as bw:
        assert bw.isBigWig()
        assert set(bw.chroms().keys()) == {"chr1", "chr2"}
        ivs = bw.intervals("chr1")
        assert ivs is not None and len(ivs) > 0
        assert all(np.isfinite(v) for _, _, v in ivs)

    # 3. BEDPE + UCSC interact + Cicero link export
    tss_df = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"],
        "tss": [10_500, 30_500, 15_500],
        "gene_start": [10_500, 30_500, 15_500],
        "gene_end": [12_500, 32_500, 17_500],
        "strand": ["+", "-", "+"],
        "gene_name": ["GENE_A", "GENE_B", "GENE_C"],
    })
    links_mock = pd.DataFrame({
        "chrom": ["chr1", "chr2"],
        "start": [10_000, 15_000],
        "end": [10_512, 15_512],
        "gene_name": ["GENE_A", "GENE_C"],
        "distance_bp": [256, 256],
        "z_link": [4.5, 3.8],
        "p_trans": [0.001, 0.005],
        "cis_prior": [0.5, 0.5],
        "qvalue": [0.01, 0.02],
        "p_link": [0.92, 0.85],
        "significant": [True, True],
    })
    bedpe_p = tmp_path / "links.bedpe"
    intaglio.export_links_bedpe(links_mock, tss_df, bedpe_p)
    bp_lines = [ln for ln in bedpe_p.read_text().splitlines() if ln.strip()]
    assert len(bp_lines) == 2
    assert all(len(ln.split("\t")) == 10 for ln in bp_lines)

    interact_p = tmp_path / "links.interact"
    intaglio.export_links_interact(links_mock, tss_df, interact_p)
    ia_lines = [ln for ln in interact_p.read_text().splitlines() if ln.strip() and not ln.startswith("track ")]
    assert len(ia_lines) == 2 and all(len(ln.split("\t")) == 18 for ln in ia_lines)

    cicero_p = tmp_path / "links_cicero.csv"
    intaglio.export_links_cicero(links_mock, tss_df, cicero_p)
    cic_df = pd.read_csv(cicero_p)
    assert list(cic_df.columns) == ["Peak1", "Peak2", "coaccess"] and len(cic_df) == 2

    # 4. AnnData (.h5ad) & MuData (.h5mu) round-trip export
    h5ad_p = tmp_path / "out.h5ad"
    adata = intaglio.to_anndata(ds, embedding=emb, elements_df=elements, links_df=links_mock, path=h5ad_p)
    assert h5ad_p.exists()
    adata2 = ad.read_h5ad(h5ad_p)
    assert adata2.shape == ds.X_leaf.shape
    assert list(adata2.obs_names) == ds.barcodes.tolist()
    assert {"chrom", "start", "end", "gc"}.issubset(adata2.var.columns)
    assert "X_intaglio" in adata2.obsm
    assert "connectivities" in adata2.obsp
    ds_rt = intaglio.from_anndata(h5ad_p, min_leaf_count=1)
    assert ds_rt.X_leaf.shape == ds.X_leaf.shape

    md = pytest.importorskip("mudata")
    ga_mat, ga_names = model.gene_activity(tss_df)
    h5mu_p = tmp_path / "out.h5mu"
    intaglio.to_mudata(ds, embedding=emb, gene_activity=(ga_mat, ga_names), elements_df=elements, path=h5mu_p)
    assert h5mu_p.exists()
    mdata2 = md.read_h5mu(h5mu_p)
    assert "atac" in mdata2.mod and "gene_activity" in mdata2.mod

    # B4 regression: CompactChromatinStore (store_dir=...) must export cleanly via to_anndata() & to_mudata()!
    ds_store = intaglio.ingest_fragments(frag_p, barcodes, chrom_sizes, fasta_path=fa2, store_dir=tmp_path / "cstore", min_leaf_count=2)
    ad_store = intaglio.to_anndata(ds_store, embedding=emb, gene_activity=(sp.csr_matrix(ga_mat), ga_names))
    assert ad_store.shape == ds_store.X_leaf.shape
    assert sp.issparse(ad_store.obsm["X_gene_activity"])
    md_store = intaglio.to_mudata(ds_store, gene_activity=(ga_mat, ga_names))
    assert md_store.mod["atac"].shape == ds_store.X_leaf.shape

    # Polish regressions: unsorted bedGraph sorts & RLE-merges; interact/cicero honor distance_bp when tss_df=None
    ubg = tmp_path / "unsorted.bedGraph"
    intaglio.export_bedgraph(
        {"chr1": (np.array([200, 10, 100]), np.array([250, 100, 150]), np.array([3.0, 1.0, 1.0]))},
        ubg,
    )
    ubg_lines = [ln.split("\t") for ln in ubg.read_text().splitlines() if ln.strip()]
    assert [(int(c[1]), int(c[2])) for c in ubg_lines] == [(10, 150), (200, 250)]

    links_far = links_mock.copy()
    links_far["distance_bp"] = [50_000, 50_000]
    ic_no_tss = tmp_path / "no_tss.interact"
    ci_no_tss = tmp_path / "no_tss.cicero.csv"
    intaglio.export_links_interact(links_far, None, ic_no_tss)
    intaglio.export_links_cicero(links_far, None, ci_no_tss)
    cic_no_tss = pd.read_csv(ci_no_tss)
    assert cic_no_tss.loc[0, "Peak2"] == "chr1_59756_60756"


def test_in03_from_bam_and_cram_tn5_shift_and_pcr_dedup_parity(tmp_path: Path):
    """IN-03: from_bam() and from_cram() match from_fastqs() exact +4/-5 Tn5 shift and PCR dedup on unmarked BAMs."""
    pysam = pytest.importorskip("pysam")
    from intaglio.fragments import read_chrom_shard

    rng = np.random.default_rng(303)
    fa, seqs = _make_genome(tmp_path, seed=303)
    idx_p = tmp_path / "ref.iidx"
    build_index(fa, idx_p, threads=2)
    chrom_sizes = {"chr1": 100_000, "chr2": 80_000}

    # Build paired reads WITH unmarked PCR duplicates (2x-3x copies of identical fragments!)
    bcs = ["ACGTACGTACGTACGT", "TGACTGACTGACTGAC"]
    wl_p = tmp_path / "wl.txt"
    wl_p.write_text("\n".join(bcs) + "\n")

    true_frags = []  # (chrom, start, end, bc, copies)
    for bi, bc in enumerate(bcs):
        for k in range(30):
            ch = "chr1" if k < 20 else "chr2"
            st = 2000 + (bi * 25 + k * 600)
            flen = int(rng.integers(90, 220))
            copies = 3 if (k % 3 == 0) else 1
            true_frags.append((ch, st, st + flen, bc, copies))

    r1s, r2s, cbs = [], [], []
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 100_000}, {"SN": "chr2", "LN": 80_000}]}
    bam_p = tmp_path / "unmarked.bam"
    cram_p = tmp_path / "unmarked.cram"

    records_spec = []
    rid = 0
    for ch, st, en, bc, copies in true_frags:
        frag = seqs[ch][st:en]
        r1_seq = frag[:50]
        r2_seq = _rc(frag[-50:])
        for _ in range(copies):
            r1s.append(r1_seq); r2s.append(r2_seq); cbs.append(bc)
            records_spec.append((ch, st, en, r1_seq, r2_seq, bc, rid))
            rid += 1
    records_spec.sort(key=lambda x: (x[0], x[1]))

    def _write_alignment(path: Path, mode: str, **kwargs):
        with pysam.AlignmentFile(str(path), mode, header=header, **kwargs) as outf:
            for ch, st, en, r1_seq, r2_seq, bc, r_i in records_spec:
                tid = 0 if ch == "chr1" else 1
                a1 = pysam.AlignedSegment(outf.header)
                a1.query_name = f"rd_{r_i}"
                a1.query_sequence = r1_seq
                a1.flag = 0x1 | 0x2 | 0x20 | 0x40  # paired, proper, mate_rev, read1 — NO 0x400 dup flag!
                a1.reference_id = tid
                a1.reference_start = st
                a1.mapping_quality = 60
                a1.cigar = [(0, len(r1_seq))]
                a1.next_reference_id = tid
                a1.next_reference_start = en - len(r2_seq)
                a1.template_length = en - st
                a1.query_qualities = pysam.qualitystring_to_array("I" * len(r1_seq))
                a1.set_tag("CB", bc)
                outf.write(a1)

    _write_alignment(bam_p, "wb")
    _write_alignment(cram_p, "wc", reference_filename=str(fa))

    p1 = _write_fq(tmp_path / "r1.fq.gz", r1s)
    p2 = _write_fq(tmp_path / "r2.fq.gz", r2s)
    pc = _write_fq(tmp_path / "cb.fq.gz", cbs)

    ds_fq = from_fastqs(p1, p2, idx_p, cb=pc, whitelist=wl_p, min_leaf_count=1, threads=2)
    # Default: deduplicate=True, tn5_shift=False (preserves raw BAM/CRAM template coordinates, deduplicates unmarked PCR copies)
    ds_bam_def = intaglio.from_bam(bam_p, chrom_sizes, barcode_tag="CB", min_leaf_count=1)
    # Explicit opt-in tn5_shift=True: exact +4/-5 bit-for-bit parity with from_fastqs()!
    ds_bam = intaglio.from_bam(bam_p, chrom_sizes, barcode_tag="CB", min_leaf_count=1, tn5_shift=True)
    ds_cram = intaglio.from_cram(cram_p, chrom_sizes, reference_fasta=fa, barcode_tag="CB", min_leaf_count=1, tn5_shift=True)
    ds_cram_via_bam = intaglio.from_bam(cram_p, chrom_sizes, barcode_tag="CB", fasta_path=fa, min_leaf_count=1, tn5_shift=True)

    # Exact PCR dedup parity: 60 unique fragments (30 per cell), NOT 100 duplicated reads!
    assert ds_fq.cell_nfrag.tolist() == [30.0, 30.0]
    assert ds_bam_def.cell_nfrag.tolist() == [30.0, 30.0]
    assert ds_bam.cell_nfrag.tolist() == [30.0, 30.0]
    assert ds_cram.cell_nfrag.tolist() == [30.0, 30.0]
    assert ds_cram_via_bam.cell_nfrag.tolist() == [30.0, 30.0]

    # Default tn5_shift=False preserves raw template coordinates (shifted by -4/+5 vs from_fastqs)
    sh_def0 = read_chrom_shard(ds_bam_def.shard_dir, 0, 2, memmap=False)
    sh_sh0 = read_chrom_shard(ds_bam.shard_dir, 0, 2, memmap=False)
    assert np.array_equal(sh_def0[:, 0] + 4, sh_sh0[:, 0]) and np.array_equal(sh_def0[:, 1] - 5, sh_sh0[:, 1])

    # Exact +4/-5 shifted fragment intervals across chr1 and chr2 when tn5_shift=True!
    for cid in (0, 1):
        sh_fq = np.sort(read_chrom_shard(ds_fq.shard_dir, cid, 3, memmap=False).view("i4,i4,i4"), axis=0)
        sh_bam = np.sort(read_chrom_shard(ds_bam.shard_dir, cid, 2, memmap=False).view("i4,i4,i4"), axis=0)
        sh_cram = np.sort(read_chrom_shard(ds_cram.shard_dir, cid, 2, memmap=False).view("i4,i4,i4"), axis=0)
        assert np.array_equal(sh_bam, sh_fq), f"from_bam(tn5_shift=True) diverged from from_fastqs on cid={cid}"
        assert np.array_equal(sh_cram, sh_fq), f"from_cram(tn5_shift=True) diverged from from_fastqs on cid={cid}"


def test_in04_aligner_parallel_bgzf_prefetch_and_bounded_phase_c(tmp_path: Path):
    """IN-04: Parallel BGZF FASTQ inflate, async prefetch, and bounded Phase-C bucket waves."""
    import struct, zlib

    rng = np.random.default_rng(404)
    fa, seqs = _make_genome(tmp_path, seed=404)
    idx_p = tmp_path / "ref.iidx"
    build_index(fa, idx_p, threads=2)
    arc_bcs = _load_wl_sample("atac_737K-arc-v1", 8)

    r1s, r2s, cbs = [], [], []
    for i in range(4000):
        ch = "chr1" if i % 2 == 0 else "chr2"
        st = int(rng.integers(1000, 75_000))
        flen = int(rng.integers(80, 220))
        frag = seqs[ch][st : st + flen]
        r1s.append(frag[:50])
        r2s.append(_rc(frag[-50:]))
        cbs.append("CAGACGCG" + _rc(arc_bcs[i % len(arc_bcs)]))

    def _to_bgzf(path: Path, seq_list: list[str]) -> Path:
        raw = "".join(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n" for i, s in enumerate(seq_list)).encode("ascii")
        eof = bytes([0x1f,0x8b,0x08,0x04,0,0,0,0,0,0xff,6,0,0x42,0x43,2,0,0x1b,0,3,0,0,0,0,0,0,0,0,0])
        with open(path, "wb") as out:
            for off in range(0, len(raw), 8192):
                blk = raw[off : off + 8192]
                co = zlib.compressobj(level=3, method=zlib.DEFLATED, wbits=-15)
                cd = co.compress(blk) + co.flush()
                bsize = 18 + len(cd) + 8 - 1
                hdr = bytes([0x1f,0x8b,0x08,0x04,0,0,0,0,0,0xff,6,0,0x42,0x43,2,0]) + struct.pack("<H", bsize)
                ftr = struct.pack("<II", zlib.crc32(blk) & 0xFFFFFFFF, len(blk))
                out.write(hdr + cd + ftr)
            out.write(eof)
        return path

    b1 = _to_bgzf(tmp_path / "r1.bgz.fq.gz", r1s)
    b2 = _to_bgzf(tmp_path / "r2.bgz.fq.gz", r2s)
    bc = _to_bgzf(tmp_path / "cb.bgz.fq.gz", cbs)
    g1 = _write_fq(tmp_path / "r1.fq.gz", r1s, gz=True)
    g2 = _write_fq(tmp_path / "r2.fq.gz", r2s, gz=True)
    gc = _write_fq(tmp_path / "cb.fq.gz", cbs, gz=True)

    o_bgz = tmp_path / "out_bgz.tsv.gz"
    o_gz = tmp_path / "out_gz.tsv.gz"
    m_bgz = align_fastqs(b1, b2, idx_p, cb=bc, out_fragments=o_bgz, threads=64)
    m_gz = align_fastqs(g1, g2, idx_p, cb=gc, out_fragments=o_gz, threads=64)

    assert gzip.decompress(o_bgz.read_bytes()) == gzip.decompress(o_gz.read_bytes())
    # Phase C MUST cap in-flight buckets to <= 32 out of 512 (<=6.25% of genome) even when threads=64 (or 128)!
    assert "phase_c_wave_buckets" in m_bgz and 1 <= int(m_bgz["phase_c_wave_buckets"]) <= 32
    assert m_bgz.get("fastq_reader_mode") == "bgzf_parallel"
    assert m_gz.get("fastq_reader_mode") == "gzip_prefetch"


def test_in05_cell_qc_tss_frip_mito_nucleosome_signal(tmp_path: Path):
    """IN-05: cell_qc reports n_frags, tss_enrichment, frip, mito_fraction (even with canonical_only=True!), and nucleosome_signal."""
    rng = np.random.default_rng(505)
    cs_path = tmp_path / "hg.chrom.sizes"
    cs_path.write_text("chr1\t100000\nchr2\t80000\nchrM\t16569\nchrUn_GL000220v1\t50000\n")

    # Canonical chrom_sizes strips chrM from nuclear tiles, yet mito_fraction MUST still be counted!
    cs_canon = intaglio.load_chrom_sizes(cs_path, canonical_only=True)
    assert "chrM" not in cs_canon
    cs_with_mito = intaglio.load_chrom_sizes(cs_path, canonical_only=True, include_mito=True)
    assert "chrM" in cs_with_mito

    tss_df = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"],
        "tss": [20_000, 50_000, 30_000],
        "gene_start": [20_000, 50_000, 30_000],
        "gene_end": [22_000, 52_000, 32_000],
        "strand": ["+", "+", "+"],
        "gene_name": ["G1", "G2", "G3"],
    })
    elements_df = pd.DataFrame({
        "chrom": ["chr1", "chr1", "chr2"],
        "start": [19_500, 49_500, 29_500],
        "end": [20_500, 50_500, 30_500],
        "significant": [True, True, True],
    })

    barcodes = ["HEALTHY-1", "MITODEAD-1"]
    frags = []
    # HEALTHY-1: 180 nuclear (150 at TSS/peaks, 30 background; 120 NFR <147bp, 60 mono 147..294bp) + 20 chrM -> mito=0.10, nuc_sig=0.50
    for i in range(150):
        ch, t = [("chr1", 20_000), ("chr1", 50_000), ("chr2", 30_000)][i % 3]
        flen = 90 if i < 100 else 200
        s = t + int(rng.integers(-35, 35))
        frags.append((ch, s, s + flen, "HEALTHY-1"))
    for i in range(30):
        ch = "chr1" if i % 2 == 0 else "chr2"
        flen = 90 if i < 20 else 200
        s = int(rng.integers(5000, 14000))
        frags.append((ch, s, s + flen, "HEALTHY-1"))
    for i in range(20):
        s = 1000 + i * 200
        frags.append(("chrM", s, s + 120, "HEALTHY-1"))

    # MITODEAD-1: 80 nuclear uniform background (20 NFR, 60 mono -> nuc_sig=3.0) + 120 chrM -> mito=0.60
    for i in range(80):
        ch = "chr1" if i % 2 == 0 else "chr2"
        flen = 90 if i < 20 else 200
        s = int(rng.integers(2000, 14000)) if i % 2 == 0 else int(rng.integers(60000, 75000))
        frags.append((ch, s, s + flen, "MITODEAD-1"))
    for i in range(120):
        s = 500 + i * 100
        frags.append(("chrM", s, s + 120, "MITODEAD-1"))

    frags.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    frag_p = tmp_path / "qc_frags.tsv.gz"
    with gzip.open(frag_p, "wt") as fh:
        for ch, s, e, bc in frags:
            fh.write(f"{ch}\t{s}\t{e}\t{bc}\t1\n")

    ds = intaglio.ingest_fragments(frag_p, barcodes, cs_canon, min_leaf_count=1, tss_df=tss_df, elements_df=elements_df)
    assert "chrM" not in ds.chroms  # Nuclear chromatin remains completely clean!
    qc = ds.cell_qc
    assert isinstance(qc, pd.DataFrame)
    for col in ("n_frags", "tss_enrichment", "frip", "mito_fraction", "nucleosome_signal"):
        assert col in qc.columns

    assert qc.loc["HEALTHY-1", "n_frags"] == 180
    assert qc.loc["MITODEAD-1", "n_frags"] == 80
    assert qc.loc["HEALTHY-1", "mito_fraction"] == pytest.approx(20 / 200, abs=1e-6)
    assert qc.loc["MITODEAD-1", "mito_fraction"] == pytest.approx(120 / 200, abs=1e-6)
    assert qc.loc["HEALTHY-1", "nucleosome_signal"] == pytest.approx(60 / 120, abs=1e-6)
    assert qc.loc["MITODEAD-1", "nucleosome_signal"] == pytest.approx(60 / 20, abs=1e-6)
    assert qc.loc["HEALTHY-1", "tss_enrichment"] > 8.0
    assert qc.loc["MITODEAD-1", "tss_enrichment"] < 2.0
    assert qc.loc["HEALTHY-1", "frip"] == pytest.approx(150 / 180, abs=0.02)
    assert qc.loc["MITODEAD-1", "frip"] < 0.05


def test_in06_cli_entrypoint_align_and_call_elements(tmp_path: Path):
    """IN-06: Installed `intaglio` CLI runs build-index, align, call-elements, and qc cleanly."""
    rng = np.random.default_rng(606)
    fa, seqs = _make_genome(tmp_path, seed=606)
    cs_p = tmp_path / "ref.chrom.sizes"
    cs_p.write_text("chr1\t100000\nchr2\t80000\nchrM\t16569\n")

    cli_bin = shutil.which("intaglio")
    assert cli_bin is not None, "intaglio CLI script not installed in PATH"

    # 1. --version
    r_ver = subprocess.run([cli_bin, "--version"], capture_output=True, text=True)
    assert r_ver.returncode == 0 and intaglio.__version__ in r_ver.stdout

    # 2. build-index
    idx_p = tmp_path / "cli.iidx"
    r_idx = subprocess.run([cli_bin, "build-index", "--fasta", str(fa), "--out", str(idx_p), "--threads", "2"], capture_output=True, text=True)
    assert r_idx.returncode == 0, r_idx.stderr
    assert idx_p.exists()

    # 3. align
    r1s, r2s = [], []
    # Concentrated open regions + sparse background so call-elements finds real peaks
    for _ in range(300):
        st = 15_000 + int(rng.integers(-120, 120))
        frag = seqs["chr1"][st : st + 130]
        r1s.append(frag[:50]); r2s.append(_rc(frag[-50:]))
    for _ in range(250):
        st = int(rng.integers(1000, 95_000))
        frag = seqs["chr1"][st : st + 180]
        r1s.append(frag[:50]); r2s.append(_rc(frag[-50:]))
    p1 = _write_fq(tmp_path / "r1.fq.gz", r1s)
    p2 = _write_fq(tmp_path / "r2.fq.gz", r2s)
    frag_out = tmp_path / "cli_frags.tsv.gz"
    r_aln = subprocess.run(
        [cli_bin, "align", "--index", str(idx_p), "--r1", str(p1), "--r2", str(p2), "--out", str(frag_out), "--threads", "2"],
        capture_output=True, text=True,
    )
    assert r_aln.returncode == 0, r_aln.stderr
    assert frag_out.exists() and Path(str(frag_out) + ".tbi").exists()

    # 4. call-elements -> ENCODE narrowPeak
    np_out = tmp_path / "cli_elements.narrowPeak"
    r_el = subprocess.run(
        [cli_bin, "call-elements", "--fragments", str(frag_out), "--chrom-sizes", str(cs_p), "--out", str(np_out)],
        capture_output=True, text=True,
    )
    assert r_el.returncode == 0, r_el.stderr
    assert np_out.exists()
    lines = [ln for ln in np_out.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 1 and all(len(ln.split("\t")) == 10 for ln in lines)

    # 5. qc -> cell_qc TSV
    qc_out = tmp_path / "cli_qc.tsv"
    r_qc = subprocess.run(
        [cli_bin, "qc", "--fragments", str(frag_out), "--chrom-sizes", str(cs_p), "--out", str(qc_out)],
        capture_output=True, text=True,
    )
    assert r_qc.returncode == 0, r_qc.stderr
    qc_df = pd.read_csv(qc_out, sep="\t", index_col=0)
    assert {"n_frags", "mito_fraction", "nucleosome_signal"}.issubset(qc_df.columns)


def test_in02_bigwig_multilevel_bpt_and_rtree_pybigwig_parity(tmp_path: Path):
    """Pure-Python UCSC bigWig v4 writer handles >256 chroms (multi-level B+ tree) and >256 sections (multi-level R-tree)."""
    pyBigWig = pytest.importorskip("pyBigWig")
    from intaglio.export import _write_bigwig_pure_python

    # 300 chromosomes -> triggers multi-level B+ tree (>256 leaves)
    chrom_lengths = {f"scaf_{i:03d}": 50_000 for i in range(300)}
    intervals = {}
    # scaf_000 has 1,200 intervals with section_items=4 -> 300 sections -> triggers multi-level R-tree (>256 leaves)
    st0 = np.arange(0, 1200 * 20, 20, dtype=np.int64)
    en0 = st0 + 10
    vl0 = np.linspace(-2.0, 5.0, 1200, dtype=np.float32)
    intervals["scaf_000"] = (st0, en0, vl0)
    intervals["scaf_299"] = (np.array([100, 500], dtype=np.int64), np.array([150, 560], dtype=np.int64), np.array([1.25, 3.5], dtype=np.float32))

    bw_p = tmp_path / "multilevel.bw"
    _write_bigwig_pure_python(intervals, chrom_lengths, bw_p, section_items=4)
    with pyBigWig.open(str(bw_p)) as bw:
        assert bw.isBigWig()
        assert len(bw.chroms()) == 300
        ivs0 = bw.intervals("scaf_000")
        assert ivs0 is not None and len(ivs0) == 1200
        assert ivs0[0][0] == 0 and ivs0[0][1] == 10 and ivs0[0][2] == pytest.approx(-2.0, abs=1e-5)
        assert ivs0[-1][0] == 1199 * 20 and ivs0[-1][2] == pytest.approx(5.0, abs=1e-5)
        ivs_last = bw.intervals("scaf_299")
        assert ivs_last is not None and len(ivs_last) == 2
        assert ivs_last[1][2] == pytest.approx(3.5, abs=1e-5)


def test_in05_from_fastqs_organelle_qc_and_uniform_null_tss_enrichment(tmp_path: Path):
    """from_fastqs(exclude_organelle=True) still records exact cell mito_fraction, and uniform null has TSS enrichment ~ 1.0."""
    rng = np.random.default_rng(515)
    fa, seqs = _make_genome(tmp_path, seed=515)
    idx_p = tmp_path / "ref.iidx"
    build_index(fa, idx_p, threads=2)
    arc_bcs = _load_wl_sample("atac_737K-arc-v1", 2)

    r1s, r2s, cbs = [], [], []
    # Cell 0: 40 nuclear + 10 chrM (mito_fraction = 0.20); Cell 1: 20 nuclear + 30 chrM (mito_fraction = 0.60)
    for bi, (n_nuc, n_mito) in enumerate([(40, 10), (20, 30)]):
        for k in range(n_nuc):
            st = 1000 + bi * 300 + k * 1500
            frag = seqs["chr1"][st : st + 130]
            r1s.append(frag[:50]); r2s.append(_rc(frag[-50:]))
            cbs.append("CAGACGCG" + _rc(arc_bcs[bi]))
        for k in range(n_mito):
            st = 500 + bi * 200 + k * 450
            frag = seqs["chrM"][st : st + 120]
            r1s.append(frag[:50]); r2s.append(_rc(frag[-50:]))
            cbs.append("CAGACGCG" + _rc(arc_bcs[bi]))

    p1 = _write_fq(tmp_path / "r1.fq.gz", r1s)
    p2 = _write_fq(tmp_path / "r2.fq.gz", r2s)
    pc = _write_fq(tmp_path / "cb.fq.gz", cbs)
    ds = from_fastqs(p1, p2, idx_p, cb=pc, exclude_organelle=True, min_leaf_count=1, threads=2)
    assert ds.cell_qc is not None
    bc0, bc1 = f"{arc_bcs[0]}-1", f"{arc_bcs[1]}-1"
    assert ds.cell_qc.loc[bc0, "mito_fraction"] == pytest.approx(10 / 50, abs=0.05)
    assert ds.cell_qc.loc[bc1, "mito_fraction"] == pytest.approx(30 / 50, abs=0.05)

    # Pure uniform random nuclear null -> TSS enrichment centered ~ 1.0 (zero false enrichment!)
    u_frags = []
    for k in range(4000):
        s = int(rng.integers(0, 99_500))
        u_frags.append(("chr1", s, s + 120, "U0-1"))
    u_frags.sort()
    uf_p = tmp_path / "unif.tsv.gz"
    with gzip.open(uf_p, "wt") as fh:
        for ch, s, e, bc in u_frags:
            fh.write(f"{ch}\t{s}\t{e}\t{bc}\t1\n")
    tss_u = pd.DataFrame({"chrom": ["chr1"] * 10, "tss": [10_000 + i * 8_000 for i in range(10)], "gene_name": [f"G{i}" for i in range(10)]})
    ds_u = intaglio.ingest_fragments(uf_p, ["U0-1"], {"chr1": 100_000}, min_leaf_count=1, tss_df=tss_u)
    enr_u = float(ds_u.cell_qc.loc["U0-1", "tss_enrichment"])
    assert 0.4 <= enr_u <= 1.8, f"Uniform null TSS enrichment biased: {enr_u}"


def test_in03_from_bam_unsorted_bulk_dedup_and_optouts(tmp_path: Path):
    """from_bam() handles unsorted bulk BAM dedup and honors tn5_shift=False / deduplicate=False opt-outs."""
    pysam = pytest.importorskip("pysam")
    from intaglio.fragments import read_chrom_shard

    header = {"HD": {"VN": "1.6", "SO": "unsorted"}, "SQ": [{"SN": "chr1", "LN": 50_000}]}
    bam_p = tmp_path / "unsorted_bulk.bam"
    # Intentionally unsorted with duplicate (5000, 5150) x3 and distinct (1000, 1150)
    specs = [(5000, 150), (1000, 150), (5000, 150), (5000, 150)]
    with pysam.AlignmentFile(str(bam_p), "wb", header=header) as outf:
        for i, (st, tlen) in enumerate(specs):
            a = pysam.AlignedSegment(outf.header)
            a.query_name = f"r{i}"
            a.query_sequence = "A" * 50
            a.flag = 0x1 | 0x2 | 0x20 | 0x40
            a.reference_id = 0
            a.reference_start = st
            a.mapping_quality = 60
            a.cigar = [(0, 50)]
            a.next_reference_id = 0
            a.next_reference_start = st + tlen - 50
            a.template_length = tlen
            a.query_qualities = pysam.qualitystring_to_array("I" * 50)
            outf.write(a)

    ds_def = intaglio.from_bam(bam_p, {"chr1": 50_000}, barcode_tag=None, min_leaf_count=1)
    sh_def = read_chrom_shard(ds_def.shard_dir, 0, 1, memmap=False)
    assert ds_def.cell_nfrag.tolist() == [2.0]
    assert sh_def[:, :2].tolist() == [[1000, 1150], [5000, 5150]]

    ds_sh = intaglio.from_bam(bam_p, {"chr1": 50_000}, barcode_tag=None, min_leaf_count=1, tn5_shift=True)
    sh_sh = read_chrom_shard(ds_sh.shard_dir, 0, 1, memmap=False)
    assert ds_sh.cell_nfrag.tolist() == [2.0]
    assert sh_sh[:, :2].tolist() == [[1004, 1145], [5004, 5145]]

    ds_raw = intaglio.from_bam(bam_p, {"chr1": 50_000}, barcode_tag=None, min_leaf_count=1, tn5_shift=False, deduplicate=False)
    assert ds_raw.cell_nfrag.tolist() == [4.0]
    sh_raw = read_chrom_shard(ds_raw.shard_dir, 0, 1, memmap=False)
    assert sorted(sh_raw[:, :2].tolist()) == [[1000, 1150], [5000, 5150], [5000, 5150], [5000, 5150]]
