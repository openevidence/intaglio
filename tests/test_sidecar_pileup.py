"""Tests for opt-in chrM/plastid base-pileup & het-SNP sidecar collectors (v0.16.3)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import intaglio


_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_BASES = np.array(list("ACGT"))


def _rc(s: str) -> str:
    return s.translate(_COMP)[::-1]


def _rand_dna(rng: np.random.Generator, length: int) -> str:
    return "".join(_BASES[rng.integers(0, 4, size=length)])


def _write_fq(path: Path, recs: list[tuple[str, str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for nm, seq, qual in recs:
            fh.write(f"@{nm}\n{seq}\n+\n{qual}\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_pair(
    seq_chrom: str,
    start: int,
    frag_len: int,
    read_len: int,
    r1_is_fwd: bool = True,
    mut_pos_abs: dict[int, tuple[str, int]] | None = None,
    indel: tuple[int, str, str] | None = None,
    default_q: int = 35,
) -> tuple[str, str, str, str]:
    """Generate synthetic paired-end reads from seq_chrom[start:start+frag_len].

    mut_pos_abs maps 0-based chrom pos -> (forward_strand_base, phred_q).
    indel is optional (rel_pos_in_r1_fwd, 'del'|'ins', inserted_base).
    """
    frag = list(seq_chrom[start : start + frag_len])
    qs = [default_q] * frag_len
    if mut_pos_abs:
        for p, (b, q) in mut_pos_abs.items():
            if start <= p < start + frag_len:
                frag[p - start] = b
                qs[p - start] = q

    fwd_seq = frag[:read_len]
    fwd_q = qs[:read_len]
    if indel is not None:
        ip, kind, ib = indel
        if kind == "del" and 0 < ip < len(fwd_seq) - 1:
            del fwd_seq[ip]
            del fwd_q[ip]
            # Extend 1 base from chrom so read stays read_len
            fwd_seq.append(seq_chrom[start + read_len])
            fwd_q.append(default_q)
        elif kind == "ins" and 0 < ip < len(fwd_seq) - 1:
            fwd_seq.insert(ip, ib)
            fwd_q.insert(ip, default_q)
            fwd_seq = fwd_seq[:read_len]
            fwd_q = fwd_q[:read_len]

    rev_frag = frag[frag_len - read_len :]
    rev_q_fwd = qs[frag_len - read_len :]
    rev_seq = _rc("".join(rev_frag))
    rev_q = "".join(chr(33 + q) for q in rev_q_fwd[::-1])
    fwd_s = "".join(fwd_seq)
    fwd_qs = "".join(chr(33 + q) for q in fwd_q)

    if r1_is_fwd:
        return fwd_s, fwd_qs, rev_seq, rev_q
    return rev_seq, rev_q, fwd_s, fwd_qs


def _alt_base(b: str) -> str:
    return {"A": "G", "C": "T", "G": "A", "T": "C"}[b]


def test_chrm_pileup_accuracy_parity_indel_pcr_dedup_and_snp_bed(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261231)
    chr1 = _rand_dna(rng, 40000)
    # Use NC_012920.1 WITHOUT description text to verify name-based organelle fallback too!
    chrm = _rand_dna(rng, 16569)
    fa = tmp_path / "ref.fa"
    fa.write_text(f">chr1\n{chr1}\n>NC_012920.1\n{chrm}\n", encoding="utf-8")
    iidx = tmp_path / "ref.iidx"
    intaglio.build_index(fa, iidx, threads=2)

    wl = tmp_path / "wl.txt"
    bcs = ["AAACGAACAAGCAACG", "AAACGAAGTAGAGCTG", "AAACGAATCAGTGATC"]
    wl.write_text("\n".join(bcs) + "\n", encoding="utf-8")

    # Planted somatic mtDNA variant at NC_012920.1:2000 on BC0 (2 ref + 2 alt across distinct fragments)
    pos_var = 2000
    ref_v = chrm[pos_var]
    alt_v = _alt_base(ref_v)
    # Planted PCR-jackpot artifact at pos 2020 (5 identical copies of 1 fragment -> must dedup to 1!)
    pos_dup = 2020
    alt_dup = _alt_base(chrm[pos_dup])
    # Planted low-baseQ error at pos 4000 (baseQ=10 < 20 -> must NOT be counted!)
    pos_lowq = 4000
    alt_lowq = _alt_base(chrm[pos_lowq])
    # Planted 1-bp deletion at rel 10 inside R1 on BC1 with downstream SNP at pos 6030 (zero frameshift!)
    pos_indel_frag = 6000
    pos_indel_snp = 6030
    alt_indel_snp = _alt_base(chrm[pos_indel_snp])

    # Planted nuclear het SNPs on chr1 for --snp-bed
    snp1_pos = 10025
    snp2_pos = 20025
    snp1_alt = _alt_base(chr1[snp1_pos])
    snp2_alt = _alt_base(chr1[snp2_pos])
    bed_p = tmp_path / "het_snps.bed"
    bed_p.write_text(
        f"# common het sites\n"
        f"chr1\t{snp1_pos}\t{snp1_pos + 1}\t{chr1[snp1_pos]}\t{snp1_alt}\n"
        f"chr1\t{snp2_pos}\t{snp2_pos + 1}\n",  # 3-col auto-ref test!
        encoding="utf-8",
    )

    r1_recs: list[tuple[str, str, str]] = []
    r2_recs: list[tuple[str, str, str]] = []
    cb_recs: list[tuple[str, str, str]] = []
    rid = 0

    def add(bc: str, r1s: str, r1q: str, r2s: str, r2q: str) -> None:
        nonlocal rid
        rid += 1
        nm = f"read_{rid}"
        r1_recs.append((nm, r1s, r1q))
        r2_recs.append((nm, r2s, r2q))
        cb_recs.append((nm, bc, "I" * len(bc)))

    # Nuclear reads across all 3 barcodes (including het SNP1 & SNP2 + PCR duplicate on SNP1)
    for bci, bc in enumerate(bcs):
        for k in range(25):
            st = 1000 + bci * 5000 + k * 140
            add(bc, *_make_pair(chr1, st, 180, 50, r1_is_fwd=(k % 2 == 0)))
    # BC0: 1 ref + 1 alt on SNP1 (plus 3x PCR dup of alt -> must dedup to 1 ref, 1 alt!)
    add(bcs[0], *_make_pair(chr1, 10000, 180, 50, r1_is_fwd=True))
    dup_snp = _make_pair(chr1, 10005, 185, 50, r1_is_fwd=False, mut_pos_abs={snp1_pos: (snp1_alt, 35)})
    for _ in range(3):
        add(bcs[0], *dup_snp)
    # BC1: 1 alt on SNP2 (3-col BED)
    add(bcs[1], *_make_pair(chr1, 20000, 180, 50, r1_is_fwd=True, mut_pos_abs={snp2_pos: (snp2_alt, 36)}))

    # BC0 chrM: 2 distinct ref fragments (1 fwd-R1, 1 rev-R1) + 2 distinct alt fragments (1 fwd-R1, 1 rev-R1) covering pos_var=2000
    add(bcs[0], *_make_pair(chrm, 1980, 160, 50, r1_is_fwd=True))
    add(bcs[0], *_make_pair(chrm, 1982, 162, 50, r1_is_fwd=False))
    add(bcs[0], *_make_pair(chrm, 1984, 164, 50, r1_is_fwd=True, mut_pos_abs={pos_var: (alt_v, 36)}))
    add(bcs[0], *_make_pair(chrm, 1986, 166, 50, r1_is_fwd=False, mut_pos_abs={pos_var: (alt_v, 36)}))
    # BC0 chrM: 5x PCR duplicate with alt_dup at pos_dup=2020 -> must dedup to 1 molecule!
    pcr_pair = _make_pair(chrm, 2005, 170, 50, r1_is_fwd=True, mut_pos_abs={pos_dup: (alt_dup, 35)})
    for _ in range(5):
        add(bcs[0], *pcr_pair)

    # BC1 chrM: indel-safe alignment (1-bp deletion at rel 10 inside R1, SNP at abs 6030!)
    add(
        bcs[1],
        *_make_pair(
            chrm, pos_indel_frag, 180, 50, r1_is_fwd=True,
            mut_pos_abs={pos_indel_snp: (alt_indel_snp, 36)},
            indel=(10, "del", ""),
        ),
    )

    # BC2 chrM: low baseQ=10 at pos_lowq=4000 -> must NOT be tallied at pos_lowq!
    add(bcs[2], *_make_pair(chrm, 3980, 170, 50, r1_is_fwd=True, mut_pos_abs={pos_lowq: (alt_lowq, 10)}))

    r1p, r2p, cbp = tmp_path / "r1.fq", tmp_path / "r2.fq", tmp_path / "cb.fq"
    _write_fq(r1p, r1_recs); _write_fq(r2p, r2_recs); _write_fq(cbp, cb_recs)

    # 1. Parity proof: OFF vs chrM-ON vs chrM+SNP-ON (both exclude_organelle=False and True!)
    for excl in (False, True):
        f_off = tmp_path / f"frags_off_{int(excl)}.tsv.gz"
        f_on = tmp_path / f"frags_on_{int(excl)}.tsv.gz"
        chrm_zst = tmp_path / f"chrm_{int(excl)}.zst"
        snp_zst = tmp_path / f"snp_{int(excl)}.zst"

        m_off = intaglio.align_fastqs(
            r1p, r2p, iidx, cb=cbp, out_fragments=f_off, whitelist=wl,
            min_mapq=30, exclude_organelle=excl, threads=2,
        )
        m_on = intaglio.align_fastqs(
            r1p, r2p, iidx, cb=cbp, out_fragments=f_on, whitelist=wl,
            min_mapq=30, exclude_organelle=excl, threads=2,
            save_chrm_pileup=chrm_zst, snp_bed=bed_p, save_snp_pileup=snp_zst,
        )
        assert _sha256(f_off) == _sha256(f_on), f"Fragment SHA-256 parity broke for exclude_organelle={excl}"
        for k in ("total_pairs", "mapped_pairs", "unique_fragments", "pcr_duplicates", "n_unique_barcodes"):
            assert m_off[k] == m_on[k], f"Metric {k} drifted: {m_off[k]} != {m_on[k]}"
        assert np.array_equal(m_off["len_hist"], m_on["len_hist"])

        # Verify chrM pileup captured EVERY organelle read EVEN when exclude_organelle=True!
        cp = intaglio.load_chrm_pileup(chrm_zst)
        assert cp["metadata"]["n_unique_frags"] == 7  # 4 + 1(deduped 5) + 1(indel) + 1(lowq)
        bc_to_i = {str(b): i for i, b in enumerate(cp["barcodes"])}

        # Helper to look up counts at (bc, pos)
        def get_chrm_row(bc: str, pos: int) -> dict[str, int]:
            bi = bc_to_i[bc]
            m = (cp["barcode_idx"] == bi) & (cp["pos"] == pos)
            assert int(m.sum()) == 1, f"Expected 1 row for {(bc, pos)}, got {int(m.sum())}"
            idx0 = int(np.flatnonzero(m)[0])
            return {k: int(cp[k][idx0]) for k in ("A_fwd", "C_fwd", "G_fwd", "T_fwd", "A_rev", "C_rev", "G_rev", "T_rev", "A_cnt", "C_cnt", "G_cnt", "T_cnt")}

        # BC0 somatic heteroplasmy at pos_var=2000: exact 2 ref + 2 alt, strand-balanced (1 fwd, 1 rev each)
        # Note: R1 covers [1980..2030) on fwd-R1 pairs AND R2 covers [1980..2030) on rev-R1 pairs?
        # Wait: frag_len=160..166, read_len=50 -> fwd mate covers [start..start+50), rev mate covers [end-50..end)!
        # So pos_var=2000 is covered by the forward-strand mate on ALL 4 fragments (R1 on fwd-R1, R2 on rev-R1)!
        row_v = get_chrm_row(bcs[0], pos_var)
        assert row_v[f"{ref_v}_cnt"] == 2
        assert row_v[f"{alt_v}_cnt"] == 2
        assert row_v[f"{alt_v}_fwd"] == 2 and row_v[f"{alt_v}_rev"] == 0

        # BC0 PCR dedup at pos_dup=2020: 5 identical copies collapsed to 1 alt (plus 4 ref from the 4 earlier fragments!)
        row_d = get_chrm_row(bcs[0], pos_dup)
        assert row_d[f"{alt_dup}_cnt"] == 1, f"PCR dedup failed: expected 1, got {row_d}"

        # BC1 indel-safe downstream SNP at EXACT pos 6030 (zero 1-bp frameshift!)
        row_ind = get_chrm_row(bcs[1], pos_indel_snp)
        assert row_ind[f"{alt_indel_snp}_cnt"] == 1
        assert row_ind[f"{alt_indel_snp}_fwd"] == 1

        # BC2 low baseQ=10 at pos_lowq=4000 must NOT be counted!
        bi2 = bc_to_i[bcs[2]]
        m_lq = (cp["barcode_idx"] == bi2) & (cp["pos"] == pos_lowq)
        assert int(m_lq.sum()) == 0, "baseQ < 20 base leaked into chrM pileup!"
        # Neighboring base pos_lowq+1 (baseQ=35) IS counted
        row_hiq = get_chrm_row(bcs[2], pos_lowq + 1)
        assert row_hiq[f"{chrm[pos_lowq + 1]}_cnt"] == 1

        # Verify SNP BED sidecar (PCR deduped: BC0 SNP1 = 1 ref, 1 alt; BC1 SNP2 = 1 alt!)
        sp = intaglio.load_snp_pileup(snp_zst)
        sbc_to_i = {str(b): i for i, b in enumerate(sp["barcodes"])}
        m_s1 = (sp["barcode_idx"] == sbc_to_i[bcs[0]]) & (sp["site_idx"] == 0)
        assert int(m_s1.sum()) == 1
        j1 = int(np.flatnonzero(m_s1)[0])
        assert int(sp["ref_cnt"][j1]) == 1 and int(sp["alt_cnt"][j1]) == 1
        assert int(sp["ref_fwd"][j1]) == 1 and int(sp["alt_fwd"][j1]) == 1  # both hit by fwd mate at 10025

        m_s2 = (sp["barcode_idx"] == sbc_to_i[bcs[1]]) & (sp["site_idx"] == 1)
        assert int(m_s2.sum()) == 1
        j2 = int(np.flatnonzero(m_s2)[0])
        assert int(sp["ref_cnt"][j2]) == 0 and int(sp["alt_cnt"][j2]) == 1

    # 2. Thread-count (1t vs 4t) AND read-order shuffle bit-for-bit invariance!
    perm = rng.permutation(len(r1_recs))
    r1s, r2s, cbs = tmp_path / "r1_shuf.fq", tmp_path / "r2_shuf.fq", tmp_path / "cb_shuf.fq"
    _write_fq(r1s, [r1_recs[i] for i in perm])
    _write_fq(r2s, [r2_recs[i] for i in perm])
    _write_fq(cbs, [cb_recs[i] for i in perm])

    c1, c4, cs = tmp_path / "c1.zst", tmp_path / "c4.zst", tmp_path / "cs.zst"
    s1, s4, ss = tmp_path / "s1.zst", tmp_path / "s4.zst", tmp_path / "ss.zst"
    intaglio.align_fastqs(r1p, r2p, iidx, cb=cbp, out_fragments=tmp_path / "f1.tsv", whitelist=wl, threads=1, save_chrm_pileup=c1, snp_bed=bed_p, save_snp_pileup=s1)
    intaglio.align_fastqs(r1p, r2p, iidx, cb=cbp, out_fragments=tmp_path / "f4.tsv", whitelist=wl, threads=4, save_chrm_pileup=c4, snp_bed=bed_p, save_snp_pileup=s4)
    intaglio.align_fastqs(r1s, r2s, iidx, cb=cbs, out_fragments=tmp_path / "fs.tsv", whitelist=wl, threads=4, save_chrm_pileup=cs, snp_bed=bed_p, save_snp_pileup=ss)
    assert _sha256(c1) == _sha256(c4) == _sha256(cs), "chrM sidecar failed 1t==4t==shuffled invariance!"
    assert _sha256(s1) == _sha256(s4) == _sha256(ss), "SNP sidecar failed 1t==4t==shuffled invariance!"

    # 3. NPZ format + from_fastqs() direct path parity + CLI smoke test!
    c_npz = tmp_path / "chrm.npz"
    ds_off = intaglio.from_fastqs(r1p, r2p, iidx, cb=cbp, whitelist=wl, min_frags_per_cell=1, min_leaf_count=1, threads=2)
    ds_on = intaglio.from_fastqs(r1p, r2p, iidx, cb=cbp, whitelist=wl, min_frags_per_cell=1, min_leaf_count=1, threads=2, save_chrm_pileup=c_npz)
    assert list(ds_off.barcodes) == list(ds_on.barcodes)
    assert np.array_equal(ds_off.X_leaf.toarray(), ds_on.X_leaf.toarray())
    cp_npz = intaglio.load_chrm_pileup(c_npz)
    cp_zst = intaglio.load_chrm_pileup(c1)
    assert list(cp_npz["barcodes"]) == list(cp_zst["barcodes"])
    assert np.array_equal(cp_npz["pos"], cp_zst["pos"])
    assert np.array_equal(cp_npz["A_cnt"], cp_zst["A_cnt"])

    # CLI end-to-end test
    cli_f = tmp_path / "cli.tsv.gz"
    cli_c = tmp_path / "cli_chrm.zst"
    cli_s = tmp_path / "cli_snp.zst"
    proc = subprocess.run(
        [
            sys.executable, "-m", "intaglio", "align",
            "--index", str(iidx), "--r1", str(r1p), "--r2", str(r2p), "--cb", str(cbp),
            "-o", str(cli_f), "--whitelist", str(wl), "--threads", "2",
            "--save-chrm-pileup", str(cli_c), "--snp-bed", str(bed_p), "--save-snp-pileup", str(cli_s),
        ],
        capture_output=True, text=True, check=True,
    )
    assert _sha256(cli_c) == _sha256(c1)
    assert _sha256(cli_s) == _sha256(s1)


def test_chrm_reverse_strand_low_mapq_and_empty_sidecar(tmp_path: Path) -> None:
    rng = np.random.default_rng(7711)
    # Build chr1 + chrM containing a 1,000-bp exact duplicate repeat inside chrM (MAPQ <= 3 < 20!)
    chr1 = _rand_dna(rng, 25000)
    chrm_list = list(_rand_dna(rng, 16569))
    rep_block = list(_rand_dna(rng, 1000))
    chrm_list[10000:11000] = rep_block
    chrm_list[12000:13000] = rep_block
    chrm = "".join(chrm_list)

    fa = tmp_path / "ref2.fa"
    fa.write_text(f">chr1\n{chr1}\n>chrM\n{chrm}\n", encoding="utf-8")
    iidx = tmp_path / "ref2.iidx"
    intaglio.build_index(fa, iidx, threads=2)

    wl = tmp_path / "wl2.txt"
    bc0 = "AAACGAACAAGCAACG"
    wl.write_text(bc0 + "\n", encoding="utf-8")

    # pos_both = 3130: covered by FWD mate on frag [3110..3270) AND by REV mate on frag [3000..3160)!
    pos_both = 3130
    alt_b = _alt_base(chrm[pos_both])
    r1s, r2s, cbs = [], [], []

    def add(pair: tuple[str, str, str, str], tag: str) -> None:
        r1s.append((tag, pair[0], pair[1]))
        r2s.append((tag, pair[2], pair[3]))
        cbs.append((tag, bc0, "I" * len(bc0)))

    # Nuclear reads
    for k in range(10):
        add(_make_pair(chr1, 1000 + k * 200, 180, 50, r1_is_fwd=True), f"nuc_{k}")
    # Forward-strand mate covers pos_both (start=3110, frag=160 -> fwd mate [3110..3160))
    add(_make_pair(chrm, 3110, 160, 50, r1_is_fwd=True, mut_pos_abs={pos_both: (alt_b, 36)}), "chrm_fwd")
    # Reverse-strand mate covers pos_both (start=3000, frag=160 -> rev mate [3110..3160))
    add(_make_pair(chrm, 3000, 160, 50, r1_is_fwd=True, mut_pos_abs={pos_both: (alt_b, 36)}), "chrm_rev")
    # Exact 2-copy repeat inside chrM [10200..10360) -> MAPQ <= 3 < 20, MUST be excluded from pileup!
    add(_make_pair(chrm, 10200, 160, 50, r1_is_fwd=True), "chrm_low_mapq")

    r1p, r2p, cbp = tmp_path / "r1.fq", tmp_path / "r2.fq", tmp_path / "cb.fq"
    _write_fq(r1p, r1s); _write_fq(r2p, r2s); _write_fq(cbp, cbs)

    out_c = tmp_path / "both_strands.zst"
    intaglio.align_fastqs(r1p, r2p, iidx, cb=cbp, out_fragments=tmp_path / "f.tsv", whitelist=wl, threads=2, save_chrm_pileup=out_c)
    cp = intaglio.load_chrm_pileup(out_c)
    assert cp["metadata"]["n_unique_frags"] == 2  # low-MAPQ repeat excluded!
    m = cp["pos"] == pos_both
    assert int(m.sum()) == 1
    j = int(np.flatnonzero(m)[0])
    assert int(cp[f"{alt_b}_fwd"][j]) == 1 and int(cp[f"{alt_b}_rev"][j]) == 1
    assert int(cp[f"{alt_b}_cnt"][j]) == 2
    # Verify 0 counts anywhere inside the 2-copy repeat [10200..10360)
    assert int(((cp["pos"] >= 10200) & (cp["pos"] < 10360)).sum()) == 0

    # Empty chrM sidecar (only nuclear reads) must write & load cleanly with 0 entries!
    r1n, r2n, cbn = tmp_path / "r1n.fq", tmp_path / "r2n.fq", tmp_path / "cbn.fq"
    _write_fq(r1n, r1s[:10]); _write_fq(r2n, r2s[:10]); _write_fq(cbn, cbs[:10])
    out_empty = tmp_path / "empty_chrm.zst"
    intaglio.align_fastqs(r1n, r2n, iidx, cb=cbn, out_fragments=tmp_path / "fn.tsv", whitelist=wl, threads=2, save_chrm_pileup=out_empty)
    cpe = intaglio.load_chrm_pileup(out_empty)
    assert len(cpe["pos"]) == 0 and len(cpe["barcodes"]) == 0



def test_b2_b3_n1_n2_n5_n6_sidecar_audit_regressions(tmp_path: Path) -> None:
    """Regressions for B2 (sidecar_min_mapq=20 under min_mapq=30), B3 (real baseQ & zero A>C>G>T bias), N1 (chrM SNPs), N2 (-o -), N5 (.bed.gz + 6-col A/G), N6 (<0 check)."""
    import gzip
    import subprocess
    import sys
    import intaglio

    rng = np.random.default_rng(1642)
    bases = np.array(list("ACGT"))
    def rseq(n: int) -> str:
        return "".join(rng.choice(bases, size=n))
    _tr = str.maketrans("ACGTacgt", "TGCAtgca")
    def _revcomp(s: str) -> str:
        return s.translate(_tr)[::-1]

    chrm_seq = list(rseq(8000))
    chrm_seq[2035] = "T"
    chrm_str = "".join(chrm_seq)

    chr1_parts = [rseq(1200)]
    numt_core = list(chrm_str[1900:2250])
    # Insert 10x 2-SNP paralogs of chrm[1900:2250] into chr1 so a read from chrM:2000..2150 has 20 <= MAPQ < 30!
    for pi in range(10):
        copy = list(numt_core)
        p1, p2 = 110 + (pi % 3) * 6, 210 + (pi % 3) * 6
        copy[p1] = "ACGT"[("ACGT".index(copy[p1]) + 1) % 4]
        copy[p2] = "ACGT"[("ACGT".index(copy[p2]) + 2) % 4]
        chr1_parts.append("".join(copy))
        chr1_parts.append(rseq(900))
    chr1_parts.append(rseq(8000))
    chr1_list = list("".join(chr1_parts))
    snp_pos = len(chr1_list) - 4000
    chr1_list[snp_pos] = "T"
    snp_pos2 = len(chr1_list) - 2000
    chr1_list[snp_pos2] = "A"
    chr1_str = "".join(chr1_list)

    fa = tmp_path / "numt_ref.fa"
    fa.write_text(f">chr1\n{chr1_str}\n>chrM\n{chrm_str}\n", encoding="utf-8")
    iidx = tmp_path / "numt_ref.iidx"
    intaglio.build_index(fa, iidx)

    # N5: gzipped 6-column BED with A/G notation + chrM SNP (N1)
    snp_bed_gz = tmp_path / "snps.bed.gz"
    with gzip.open(snp_bed_gz, "wt", encoding="utf-8") as fh:
        fh.write(f"chr1\t{snp_pos}\t{snp_pos + 1}\tT/A\t0\t+\n")
        fh.write(f"chr1\t{snp_pos2}\t{snp_pos2 + 1}\tA/T\t0\t+\n")
        fh.write("chrM\t2035\t2036\tT/C\t0\t+\n")

    wl = tmp_path / "wl.txt"
    bc = "AAACGAACAAGCAACG"
    wl.write_text(bc + "\n", encoding="utf-8")

    r1_recs, r2_recs, cb_recs = [], [], []
    def add_pair(name: str, seq1: str, q1: str, seq2: str, q2: str) -> None:
        r1_recs.append(f"@{name}\n{seq1}\n+\n{q1}\n")
        r2_recs.append(f"@{name}\n{seq2}\n+\n{q2}\n")
        cb_recs.append(f"@{name}\n{bc}\n+\n{'I' * len(bc)}\n")

    # 1. B2 NUMT-adjacent chrM read pair (exact on chrM:2000..2150, 2-SNP away from 10x chr1 NUMTs -> 20 <= MAPQ < 30)
    s_numt_r1 = chrm_str[2000:2050]
    s_numt_r2 = _revcomp(chrm_str[2100:2150])
    add_pair("numt_chrm", s_numt_r1, "I" * 50, s_numt_r2, "I" * 50)

    # 2. B3 Case 1: 70-bp overlapping short-NFR pair at snp_pos (ref=T, alt=A):
    #    R1 has true 'T' at Q=40 ('I'), overlapping R2 has sequencing error 'A' at Q=20 ('5')!
    f1 = list(chr1_str[snp_pos - 25 : snp_pos + 45])
    r1_s = "".join(f1[:50])
    r1_q = "I" * 50
    f1_err = list(f1)
    f1_err[25] = "A"
    r2_s = _revcomp("".join(f1_err[20:70]))
    r2_q_fwd = ["I"] * 50
    r2_q_fwd[5] = "5"
    r2_q = "".join(reversed(r2_q_fwd))
    add_pair("b3_overlap_T40_vs_A20", r1_s, r1_q, r2_s, r2_q)

    # 3. B3 Case 2 (reverse symmetry): 70-bp overlapping pair at snp_pos2 (ref=A, alt=T):
    #    R1 has error 'T' at Q=20 ('5'), overlapping R2 has true 'A' at Q=40 ('I')!
    f2 = list(chr1_str[snp_pos2 - 25 : snp_pos2 + 45])
    f2_err = list(f2)
    f2_err[25] = "T"
    r1_s2 = "".join(f2_err[:50])
    r1_q2 = "I" * 25 + "5" + "I" * 24
    r2_s2 = _revcomp("".join(f2[20:70]))
    r2_q2 = "I" * 50
    add_pair("b3_overlap_T20_vs_A40", r1_s2, r1_q2, r2_s2, r2_q2)

    r1p, r2p, cbp = tmp_path / "r1.fq", tmp_path / "r2.fq", tmp_path / "cb.fq"
    r1p.write_text("".join(r1_recs), encoding="utf-8")
    r2p.write_text("".join(r2_recs), encoding="utf-8")
    cbp.write_text("".join(cb_recs), encoding="utf-8")

    frag_off = tmp_path / "off.tsv.gz"
    frag_on = tmp_path / "on.tsv.gz"
    chrm_sc = tmp_path / "chrm.intm.zst"
    snp_sc = tmp_path / "snp.ints.zst"

    m_off = intaglio.align_fastqs(r1p, r2p, iidx, cb=cbp, out_fragments=frag_off, whitelist=wl, min_mapq=30, threads=2)
    m_on = intaglio.align_fastqs(
        r1p, r2p, iidx, cb=cbp, out_fragments=frag_on, whitelist=wl, min_mapq=30, threads=2,
        save_chrm_pileup=chrm_sc, snp_bed=snp_bed_gz, save_snp_pileup=snp_sc,
        sidecar_min_mapq=20, sidecar_min_baseq=20,
    )
    assert frag_off.read_bytes() == frag_on.read_bytes()
    assert m_off["mapped_pairs"] == m_on["mapped_pairs"] == 2

    # B2: NUMT-adjacent chrM read (20 <= MAPQ < 30) MUST be captured in chrM sidecar!
    cp = intaglio.load_chrm_pileup(chrm_sc)
    assert cp["metadata"]["n_unique_frags"] == 1
    assert len(cp["pos"]) == 100

    # B3 + N1 + N5: SNP sidecar from .bed.gz 6-col BED captures BOTH nuclear SNPs with exact Q=40 wins AND chrM SNP!
    sp = intaglio.load_snp_pileup(snp_sc)
    by_site = {
        (sp["contig_names"][int(sp["site_contig_idx"][int(si)])], int(sp["site_pos"][int(si)])): (
            int(rf) + int(rr), int(af) + int(ar), int(oc)
        )
        for si, rf, af, rr, ar, oc in zip(
            sp["site_idx"], sp["ref_fwd"], sp["alt_fwd"], sp["ref_rev"], sp["alt_rev"], sp["other_cnt"]
        )
    }
    assert by_site[("chr1", snp_pos)] == (1, 0, 0), f"B3 bias detected: {by_site}"
    assert by_site[("chr1", snp_pos2)] == (1, 0, 0), f"B3 symmetry failed: {by_site}"
    assert by_site[("chrM", 2035)] == (1, 0, 0), f"N1 chrM SNP dropped: {by_site}"

    # N2: CLI align -o - --snp-bed without --save-snp-pileup MUST exit non-zero!
    proc = subprocess.run(
        [sys.executable, "-m", "intaglio", "align", "--index", str(iidx), "--r1", str(r1p), "--r2", str(r2p),
         "--cb", str(cbp), "--whitelist", str(wl), "-o", "-", "--snp-bed", str(snp_bed_gz)],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0

    # N6: from_fastqs must reject negative sidecar_min_mapq / sidecar_min_baseq
    with pytest.raises(ValueError, match="non-negative"):
        intaglio.Intaglio().from_fastqs(r1p, r2p, iidx, cb=cbp, whitelist=wl, sidecar_min_mapq=-1)
