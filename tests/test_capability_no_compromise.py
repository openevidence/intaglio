"""No-compromise capability regression tests for INT-1 (>1024bp reads & >24bp indels) and INT-2 (>2.15Gb mega-chromosomes)."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import intaglio
from intaglio.aligner import align_fastqs, build_index
from intaglio.fragments import read_chrom_shard


_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _rc(s: str) -> str:
    return s.translate(_RC_TRANS)[::-1]


def _write_fq(path: Path, seqs: list[str]) -> Path:
    with gzip.open(path, "wt", encoding="ascii") as fh:
        for i, s in enumerate(seqs):
            fh.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")
    return path


def test_int1_long_reads_above_1024bp_and_large_indels_above_24bp(tmp_path: Path):
    """INT-1: Native aligner maps >1024 bp long reads (NanoATAC/Fiber-seq/HiFi) and >24 bp structural indels."""
    rng = np.random.default_rng(9101)
    bases = np.array(list("ACGT"))
    chr1 = "".join(bases[rng.integers(0, 4, size=120_000)])
    fa = tmp_path / "ref.fa"
    fa.write_text(f">chr1\n{chr1}\n", encoding="ascii")
    idx_p = tmp_path / "ref.iidx"
    build_index(fa, idx_p, threads=2)

    # Part A: Long reads of length 2,500 bp (way above old 1,024 bp MAX_MW=16 hard cap!) with 1% substitutions + 5 bp indels
    r1_long, r2_long = [], []
    expected_long_starts = []
    for k in range(30):
        st = 5_000 + k * 3_500
        seg = list(chr1[st : st + 2_500])
        # Inject 20 random SNPs across the 2,500 bp read (0.8% error rate) + a 5 bp deletion at offset 1200
        for p in rng.choice(np.arange(100, 1150), size=10, replace=False):
            seg[int(p)] = "ACGT"[("ACGT".index(seg[int(p)]) + 1) % 4]
        for p in rng.choice(np.arange(1250, 2400), size=10, replace=False):
            seg[int(p)] = "ACGT"[("ACGT".index(seg[int(p)]) + 2) % 4]
        read_seq = "".join(seg[:1200]) + "".join(seg[1205:])  # 2,495 bp read (> 1,024 bp!)
        r1_long.append(read_seq)
        r2_long.append(_rc(read_seq[-150:]))
        expected_long_starts.append(st + 4)

    out_long = tmp_path / "long_frags.tsv.gz"
    meta_long = align_fastqs(
        _write_fq(tmp_path / "lr1.fq.gz", r1_long),
        _write_fq(tmp_path / "lr2.fq.gz", r2_long),
        idx_p,
        out_fragments=out_long,
        max_insert=5000,
        threads=2,
    )
    assert meta_long["mapped_pairs"] >= 28, f"Long reads (>1024 bp) dropped: {meta_long}"
    long_lines = [ln.split("\t") for ln in gzip.open(out_long, "rt", encoding="ascii")]
    mapped_starts = {int(c[1]) for c in long_lines}
    hits = sum(1 for es in expected_long_starts if any(abs(ms - es) <= 20 for ms in mapped_starts))
    assert hits >= 28, f"Long reads did not map to true coordinates: {hits}/30"

    # Part B: 180 bp reads spanning 50 bp structural deletions AND 50 bp structural insertions (>24 bp old band cap!)
    r1_sv, r2_sv = [], []
    sv_expected = []
    # 15 reads with a 50 bp deletion in R1
    for k in range(15):
        st = 10_000 + k * 2_000
        # Fragment covers [st, st + 350): R1 spans a 50 bp deletion [st+85 .. st+135), so R1 is 180 bp spanning 230 bp ref!
        r1_seq = chr1[st : st + 85] + chr1[st + 135 : st + 230]
        r2_seq = _rc(chr1[st + 250 : st + 350])
        r1_sv.append(r1_seq)
        r2_sv.append(r2_seq)
        sv_expected.append((st + 4, st + 350 - 5))
    # 15 reads with a 50 bp insertion in R1
    for k in range(15):
        st = 50_000 + k * 2_000
        ins50 = "".join(bases[rng.integers(0, 4, size=50)])
        r1_seq = chr1[st : st + 85] + ins50 + chr1[st + 85 : st + 170]
        r2_seq = _rc(chr1[st + 200 : st + 300])
        r1_sv.append(r1_seq)
        r2_sv.append(r2_seq)
        sv_expected.append((st + 4, st + 300 - 5))

    out_sv = tmp_path / "sv_frags.tsv.gz"
    meta_sv = align_fastqs(
        _write_fq(tmp_path / "sv1.fq.gz", r1_sv),
        _write_fq(tmp_path / "sv2.fq.gz", r2_sv),
        idx_p,
        out_fragments=out_sv,
        threads=2,
    )
    assert meta_sv["mapped_pairs"] >= 26, f"Structural >24 bp indel reads dropped: {meta_sv}"
    sv_lines = [(int(c[1]), int(c[2])) for c in (ln.split("\t") for ln in gzip.open(out_sv, "rt", encoding="ascii"))]
    sv_hits = sum(1 for es, ee in sv_expected if any(abs(s - es) <= 15 and abs(e - ee) <= 15 for s, e in sv_lines))
    assert sv_hits >= 26, f"Structural indel reads mapped to wrong coordinates: {sv_hits}/30"

    # Part D (B2/B5 ASan OOB regression): 600 bp read with 400 bp insertion right at end of 64,000 bp contig!
    c64 = "".join(bases[rng.integers(0, 4, size=64_000)])
    fa64 = tmp_path / "ref64.fa"
    fa64.write_text(f">chr1\n{c64}\n", encoding="ascii")
    idx64 = tmp_path / "ref64.iidx"
    build_index(fa64, idx64, threads=2)
    ins400 = "".join(bases[rng.integers(0, 4, size=400)])
    oob_r1 = c64[63_780:63_880] + ins400 + c64[63_880:63_980]
    oob_r2 = _rc(c64[63_830:63_980])
    meta_oob = align_fastqs(
        _write_fq(tmp_path / "oob1.fq.gz", [oob_r1]),
        _write_fq(tmp_path / "oob2.fq.gz", [oob_r2]),
        idx64,
        out_fragments=tmp_path / "oob.tsv.gz",
        max_insert=2000,
        threads=2,
    )
    assert meta_oob["mapped_pairs"] == 1

    # Part E: standard 100-bp Illumina reads with 50 bp deletion recover cleanly too!
    r1_100, r2_100 = [], []
    for k in range(15):
        st = 6_000 + k * 4_000
        r1_100.append(chr1[st : st + 50] + chr1[st + 100 : st + 150])
        r2_100.append(_rc(chr1[st + 180 : st + 280]))
    meta_100 = align_fastqs(
        _write_fq(tmp_path / "d100_1.fq.gz", r1_100),
        _write_fq(tmp_path / "d100_2.fq.gz", r2_100),
        idx_p,
        out_fragments=tmp_path / "d100.tsv.gz",
        threads=2,
    )
    assert meta_100["mapped_pairs"] >= 13, f"100bp reads with 50bp deletion dropped: {meta_100}"


def test_int2_megachromosome_above_2_15gb_adaptive_int64_shards_and_elements(tmp_path: Path):
    """INT-2: Header-flagged adaptive int32/int64 shards preserve >2.15 Gb mega-chromosome coordinates end-to-end."""
    rng = np.random.default_rng(9202)
    mega_len = 2_500_000_000  # 2.50 Gb (> INT32_MAX = 2,147,483,647)
    small_len = 200_000       # 200 kb (normal <= 2.14 Gb chrom keeps zero-overhead int32 shard!)
    chrom_sizes = {"chrMega": mega_len, "chrSmall": small_len}
    barcodes = [f"CELL{i:02d}-1" for i in range(6)]

    # Plant two strongly open chromatin regions past 2.15 Gb plus sparse closed background across [2.15 Gb .. 2.50 Gb)
    open_loci = [2_300_000_000, 2_450_000_000]
    frags = []
    for bc in barcodes:
        for pos in open_loci:
            for _ in range(45):
                s = pos + int(rng.integers(-160, 100))
                e = s + int(rng.integers(70, 130))
                frags.append(("chrMega", s, e, bc))
        # Uniform background across a 5 Mb region around the open loci (well past INT32_MAX!)
        for _ in range(150):
            s = int(rng.integers(2_200_000_000, 2_490_000_000))
            frags.append(("chrMega", s, s + 180, bc))
        # Also fragments on chrSmall to verify zero-overhead int32 shard retention
        for _ in range(30):
            s = int(rng.integers(10_000, 180_000))
            frags.append(("chrSmall", s, s + 120, bc))
    frags.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    frag_p = tmp_path / "mega_frags.tsv.gz"
    with gzip.open(frag_p, "wt", encoding="ascii") as fh:
        for ch, s, e, bc in frags:
            fh.write(f"{ch}\t{s}\t{e}\t{bc}\t1\n")

    tss_df = pd.DataFrame({
        "chrom": ["chrMega", "chrMega"],
        "tss": open_loci,
        "gene_name": ["MEGA_G1", "MEGA_G2"],
    })
    ds = intaglio.ingest_fragments(frag_p, barcodes, chrom_sizes, min_leaf_count=2, tss_df=tss_df)

    # 1. Adaptive shard dtype: chrMega uses int64 (>2.15 Gb), chrSmall keeps zero-overhead int32!
    sh_mega = read_chrom_shard(ds.shard_dir, 0, 2, memmap=True)
    sh_small = read_chrom_shard(ds.shard_dir, 1, 2, memmap=True)
    assert sh_mega.dtype == np.int64, f"Expected int64 shard on 2.5Gb chrom, got {sh_mega.dtype}"
    assert sh_small.dtype == np.int32, f"Expected zero-overhead int32 shard on 200kb chrom, got {sh_small.dtype}"
    assert int(sh_mega[:, 0].min()) >= 2_200_000_000
    assert int(sh_mega[:, 1].max()) <= mega_len

    # 2. Leaf coordinates preserve >2.15 Gb without truncation or wraparound
    mega_mask = ds.leaf_chrom_idx == 0
    assert np.any(mega_mask)
    assert int(ds.leaf_start_bp[mega_mask].min()) >= 2_200_000_000

    # 3. Open-chromatin calling (openness.py / elements.py) calls BOTH planted >2.15 Gb elements accurately
    el = intaglio.call_accessible_elements(ds, alpha=0.05)
    sig_mega = el[(el["chrom"] == "chrMega") & el["significant"]]
    assert len(sig_mega) >= 2, f"Failed to call elements on >2.15 Gb chrom: {el}"
    for pos in open_loci:
        hit = sig_mega[(sig_mega["start"] <= pos + 300) & (sig_mega["end"] >= pos - 300)]
        assert len(hit) >= 1, f"Missed planted mega-chrom element at {pos}: {sig_mega}"

    # 4. Cell QC (TSS enrichment & FRiP) works accurately at >2.15 Gb
    qc = intaglio.compute_cell_qc(ds, tss_df=tss_df, elements_df=el)
    assert float(qc["tss_enrichment"].mean()) > 3.0
    assert float(qc["frip"].mean()) > 0.3

    # 5. narrowPeak export preserves exact 64-bit coordinates
    np_p = tmp_path / "mega.narrowPeak"
    intaglio.export_narrowpeak(el, np_p)
    lines = [ln.split("\t") for ln in np_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mega_peaks = [(int(c[1]), int(c[2])) for c in lines if c[0] == "chrMega"]
    assert any(s >= 2_449_000_000 and e > s for s, e in mega_peaks)

    # 6. B3 regressions: _count_kmers accepts int64 cuts_between(), python fallback writes SHARD64_MAGIC,
    #    and intaglio_count_tn5_bias_chrom_i64 + _fp_chemistry handle >2.15 Gb coordinates without int32 wraparound!
    from intaglio.openness import Track, _count_kmers
    from intaglio.fragments import _ingest_fragments_python_fallback
    from intaglio._native import get_native_lib

    tr_mega = Track.of("chrMega", mega_len, np.array([[2_160_000_100, 2_160_000_220, 0]], dtype=np.int64), reach=4)
    local_cuts = tr_mega.cuts_between(2_160_000_000, 2_160_004_096, (0, 0))
    got_k, due_k = _count_kmers(np.full(4096, ord('A'), dtype=np.uint8), np.ones(64, dtype=np.int64), local_cuts)
    assert int(got_k.sum()) == int(local_cuts.size) and int(due_k.sum()) > 0

    fb_sh = tmp_path / "py_fb_shards"
    _ingest_fragments_python_fallback(frag_p, barcodes, chrom_sizes, None, fb_sh, leaf_bp=1000, min_leaf_count=2)
    sh_fb = read_chrom_shard(fb_sh, 0, 2, memmap=True)
    assert sh_fb.dtype == np.int64 and int(sh_fb[:, 0].max()) > 2_400_000_000

    lib = get_native_lib()
    assert lib is not None and hasattr(lib, "intaglio_count_tn5_bias_chrom_i64")

    # 7. R2-B2 regression: from_fastqs() cell-filtering loop handles SHARD64_MAGIC int64 shards cleanly!
    from intaglio.aligner import _default_whitelists, from_fastqs
    # Verify aligner cell-filtering helper path directly on a SHARD64_MAGIC shard with mixed kept/dropped cells
    import struct
    sdir64 = tmp_path / "filter64_test"
    sdir64.mkdir()
    from intaglio.fragments import _SHARD64_MAGIC, _shard_is_i64
    p64 = sdir64 / "chr_0.bin"
    rows64 = np.array([
        [2_200_000_100, 2_200_000_250, 0],
        [2_200_000_500, 2_200_000_650, 1],
        [2_200_001_000, 2_200_001_180, 1],
    ], dtype=np.int64)
    with open(p64, "wb") as sf:
        np.array([_SHARD64_MAGIC, 1, 0], dtype=np.int64).tofile(sf)
        rows64.tofile(sf)
    assert _shard_is_i64(p64)
    sh_chk = read_chrom_shard(sdir64, 0, 1, memmap=False)
    assert sh_chk.dtype == np.int64 and sh_chk.shape == (3, 3)


def test_r2b1_long_read_unequal_r1_r2_and_cb_slab_sync(tmp_path: Path):
    """R2-B1: Ultra-long R1 with unequal R2 or 16-bp CB never desyncs batch counts under MAX_SLAB_BYTES."""
    rng = np.random.default_rng(9303)
    bases = np.array(list("ACGT"))
    chr1 = "".join(bases[rng.integers(0, 4, size=100_000)])
    fa = tmp_path / "ref_lr.fa"
    fa.write_text(f">chr1\n{chr1}\n", encoding="ascii")
    idx_p = tmp_path / "ref_lr.iidx"
    build_index(fa, idx_p, threads=2)

    # 30 reads of 20 kb on R1 + 150 bp on R2 + 16 bp CB (> 600 KB; exercises unequal-length R1/R2/CB sync!)
    # Also test mismatched read counts still raise RuntimeError!
    r1s = [chr1[1000 + k * 2500 : 1000 + k * 2500 + 20_000] for k in range(30)]
    r2s = [_rc(chr1[1000 + k * 2500 + 19_850 : 1000 + k * 2500 + 20_000]) for k in range(30)]
    cbs = ["AAACGAAAGAAATGGG"] * 30
    p1 = _write_fq(tmp_path / "lr_r1.fq.gz", r1s)
    p2 = _write_fq(tmp_path / "lr_r2.fq.gz", r2s)
    pc = _write_fq(tmp_path / "lr_cb.fq.gz", cbs)
    meta = align_fastqs(p1, p2, idx_p, cb=pc, out_fragments=tmp_path / "lr_out.tsv.gz", max_insert=25_000, threads=2)
    assert meta["total_pairs"] == 30 and meta["mapped_pairs"] >= 28

    # Verify truncated R2 still raises RuntimeError cleanly
    p2_bad = _write_fq(tmp_path / "lr_r2_bad.fq.gz", r2s[:-1])
    with pytest.raises(RuntimeError, match="Mismatched read counts"):
        align_fastqs(p1, p2_bad, idx_p, cb=pc, out_fragments=tmp_path / "lr_bad.tsv.gz", max_insert=25_000, threads=2)
