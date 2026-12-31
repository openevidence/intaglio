"""Regression tests for v0.16.4 public-hardening fixes (P0/P1/P2 red-team suite)."""
from __future__ import annotations

import gzip
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import intaglio
from intaglio._fasta import open_fasta


def test_p0_1_fasta_plain_gz_and_missing_pyfaidx_fallback(tmp_path: Path, monkeypatch) -> None:
    fa_gz = tmp_path / "tiny.fa.gz"
    seq = "ACGT" * 500
    with gzip.open(fa_gz, "wt", encoding="ascii") as fh:
        fh.write(f">chr1\n{seq}\n")
    with open_fasta(fa_gz) as fa:
        assert "chr1" in fa
        assert len(fa["chr1"]) == 2000
        assert str(fa["chr1"][10:22]) == seq[10:22]
    monkeypatch.setitem(sys.modules, "pyfaidx", None)
    fa_plain = tmp_path / "tiny.fa"
    fa_plain.write_text(f">chr1\n{seq}\n", encoding="ascii")
    with open_fasta(fa_plain) as fa2:
        assert str(fa2["chr1"][0:8]) == "ACGTACGT"


def test_p1_1_readonly_home_native_cache_fallback(tmp_path: Path) -> None:
    ro_home = tmp_path / "ro_home"
    ro_home.mkdir()
    ro_home.chmod(0o500)
    try:
        env = dict(os.environ)
        env["HOME"] = str(ro_home)
        env.pop("INTAGLIO_CACHE_DIR", None)
        p = subprocess.run(
            [sys.executable, "-c", "import intaglio; from intaglio._native import get_native_lib; assert get_native_lib() is not None; print('OK')"],
            env=env, capture_output=True, text=True, check=True,
        )
        assert "OK" in p.stdout
    finally:
        ro_home.chmod(0o700)


def test_p1_2_narrowpeak_preserves_true_asymmetric_summit(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    clen = 200_000
    bcs = ["CELL0"]
    rows = []
    for _ in range(400):
        s = int(rng.integers(500, clen - 600))
        rows.append(f"chr1\t{s}\t{s + 160}\tCELL0\t1\n")
    for _ in range(320):
        s = int(rng.integers(50_000, 50_035))
        rows.append(f"chr1\t{s}\t{s + 85}\tCELL0\t1\n")
    for _ in range(60):
        s = int(rng.integers(50_080, 50_550))
        rows.append(f"chr1\t{s}\t{s + 110}\tCELL0\t1\n")
    rows.sort(key=lambda ln: int(ln.split("\t")[1]))
    fp = tmp_path / "asym.tsv.gz"
    with gzip.open(fp, "wt", encoding="utf-8") as fh:
        fh.writelines(rows)
    ds = intaglio.ingest_fragments(fp, bcs, {"chr1": clen}, min_leaf_count=1)
    np_p = tmp_path / "asym.narrowPeak"
    el = intaglio.call_accessible_elements(ds, alpha=0.05, out_narrowpeak=np_p)
    assert "summit_offset" in el.columns
    lines = [ln.split("\t") for ln in np_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    hit = [p for p in lines if int(p[1]) <= 50_050 and int(p[2]) >= 50_050][0]
    s, e, pk = int(hit[1]), int(hit[2]), int(hit[9])
    assert abs((s + pk) - 50_060) < 160
    assert pk < (e - s) // 2, f"Expected left-shifted summit on asymmetric peak, got pk={pk}, width={e - s}" 


def test_p1_3_and_p1_4_tile_narrowpeak_pvalue_consistency_and_empty_creation(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X0 = sp.csr_matrix(rng.poisson(0.01, size=(10, 400)).astype(np.float32))
    starts = np.arange(400, dtype=np.int64) * 256
    ds0 = intaglio.from_tile_matrix(X0, ["chr1"] * 400, starts, [256] * 400, min_leaf_count=1)
    np0 = tmp_path / "zero.narrowPeak"
    el0 = intaglio.call_accessible_elements(ds0, alpha=0.05, out_narrowpeak=np0)
    assert len(el0) == 0
    assert np0.exists() and np0.stat().st_size == 0

    X1 = np.zeros((20, 300), dtype=np.float32)
    X1[:, 80:84] = 3.0
    X1[0, ::5] = 1.0
    ds1 = intaglio.from_tile_matrix(sp.csr_matrix(X1), ["chr1"] * 300, np.arange(300) * 256, [256] * 300, min_leaf_count=1)
    np1 = tmp_path / "one.narrowPeak"
    el1 = intaglio.call_accessible_elements(ds1, alpha=0.05, out_narrowpeak=np1)
    sig = el1[el1["significant"]]
    assert len(sig) == 1
    cols = np1.read_text(encoding="utf-8").strip().split("\t")
    nlp, nlq = float(cols[7]), float(cols[8])
    assert abs(nlp - nlq) < 1e-2, f"pValue ({nlp}) != qValue ({nlq}) on 1-peak tile matrix!"


def test_p1_5_p1_6_p1_7_cli_stdout_validation_and_col5_reject(tmp_path: Path) -> None:
    cs_p = tmp_path / "chrom.sizes"
    cs_p.write_text("chr1\t100000\n", encoding="utf-8")
    frag_p = tmp_path / "ok.tsv"
    frag_p.write_text("chr1\t1000\t1150\tBC0\t1\nchr1\t1010\t1160\tBC0\t2\nchr1\t2000\t2150\tBC1\t1\n", encoding="utf-8")

    ds_path = intaglio.ingest_fragments(frag_p, ["BC0", "BC1"], cs_p, min_leaf_count=1)
    assert ds_path.X_leaf.shape[0] == 2

    p_qc = subprocess.run(
        [sys.executable, "-m", "intaglio", "qc", "--fragments", str(frag_p), "--chrom-sizes", str(cs_p), "-o", "-"],
        cwd=str(tmp_path), capture_output=True, text=True, check=True,
    )
    assert "n_frags" in p_qc.stdout
    assert not (tmp_path / "-").exists()

    empty_bed = tmp_path / "empty.narrowPeak"
    empty_bed.write_text("", encoding="utf-8")
    ucsc_bed = tmp_path / "ucsc.bed"
    ucsc_bed.write_text('track name="peaks"\n# comment\nchr1\t900\t1200\tpeak1\n', encoding="utf-8")
    for bp in (empty_bed, ucsc_bed):
        pr = subprocess.run(
            [sys.executable, "-m", "intaglio", "qc", "--fragments", str(frag_p), "--chrom-sizes", str(cs_p), "--elements", str(bp), "-o", "-"],
            cwd=str(tmp_path), capture_output=True, text=True, check=True,
        )
        assert "frip" in pr.stdout

    for bad_a in ("-0.5", "2.0", "nan"):
        pr = subprocess.run(
            [sys.executable, "-m", "intaglio", "call-elements", "--fragments", str(frag_p), "--chrom-sizes", str(cs_p), "--alpha", bad_a, "-o", "-"],
            capture_output=True, text=True,
        )
        assert pr.returncode != 0

    bad_meme = tmp_path / "bad.meme"
    bad_meme.write_text("not a meme file\n", encoding="utf-8")
    with pytest.raises(ValueError):
        intaglio.parse_meme_motifs(bad_meme)

    pr_mx = subprocess.run(
        [sys.executable, "-m", "intaglio", "qc", "--fragments", str(frag_p), "--bam", str(frag_p), "--chrom-sizes", str(cs_p), "-o", "-"],
        capture_output=True, text=True,
    )
    assert pr_mx.returncode != 0 and "mutually exclusive" in pr_mx.stderr

    pr_em = subprocess.run(
        [sys.executable, "-m", "intaglio", "embed", "--fragments", str(frag_p), "--chrom-sizes", str(cs_p)],
        capture_output=True, text=True,
    )
    assert pr_em.returncode != 0

    for bad_c5 in ("0", "-5", "nan"):
        bf = tmp_path / f"bad_{bad_c5}.tsv"
        bf.write_text(f"chr1\t1000\t1150\tBC0\t{bad_c5}\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="column 5"):
            intaglio.ingest_fragments(bf, ["BC0"], {"chr1": 100000}, min_leaf_count=1)


def test_p1_8_anndata_lossless_roundtrip_and_p2_3_bigwig_guards(tmp_path: Path) -> None:
    pytest.importorskip("anndata")
    X = sp.csr_matrix(np.array([
        [1, 0, 2, 0, 1],
        [0, 1, 2, 1, 0],
        [0, 0, 1, 0, 0],
    ], dtype=np.float32))
    ds = intaglio.from_tile_matrix(X, ["chr1"] * 5, np.arange(5) * 256, [256] * 5, min_leaf_count=1)
    assert ds.X_leaf.shape == (3, 5)
    h5 = tmp_path / "rt.h5ad"
    intaglio.to_anndata(ds, path=h5)
    ds2 = intaglio.from_anndata(h5)
    assert ds2.X_leaf.shape == (3, 5)
    assert np.array_equal(ds.X_leaf.toarray(), ds2.X_leaf.toarray())

    with pytest.raises(ValueError, match="uint32"):
        intaglio.export_bigwig(
            {"chrBig": (np.array([0], dtype=np.int64), np.array([100], dtype=np.int64), np.array([1.0], dtype=np.float32))},
            {"chrBig": 5_000_000_000},
            tmp_path / "big.bw",
        )
    with pytest.raises(ValueError, match="Overlapping"):
        intaglio.export_bedgraph(
            {"chr1": (np.array([0, 50], dtype=np.int64), np.array([100, 150], dtype=np.int64), np.array([1.0, 2.0], dtype=np.float32))},
            tmp_path / "ov.bedGraph",
        )



def test_b1_plain_fasta_gz_end_to_end_pipeline(tmp_path: Path) -> None:
    """B1 regression: plain .fa.gz (_SimpleFasta fallback) must work end-to-end across ingest, Tn5 bias, elements, and footprinting."""
    import gzip
    import intaglio
    from intaglio._fasta import _SimpleFasta

    rng = np.random.default_rng(1641)
    seq = "".join(rng.choice(list("ACGT"), size=60_000))
    fa_gz = tmp_path / "ref.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="ascii") as fh:
        fh.write(">chr1\n")
        for i in range(0, len(seq), 80):
            fh.write(seq[i : i + 80] + "\n")

    frag = tmp_path / "frags.tsv"
    lines = []
    for k in range(320):
        s = int(20_000 + (k % 120))
        lines.append(f"chr1\t{s}\t{s + 95}\tBC{k % 4}\t1\n")
    for k in range(80):
        s = int(500 + (k * 700) % 58_000)
        lines.append(f"chr1\t{s}\t{s + 140}\tBC{k % 4}\t1\n")
    frag.write_text("".join(lines), encoding="utf-8")

    fa = intaglio._fasta.open_fasta(fa_gz)
    assert isinstance(fa, _SimpleFasta)
    assert fa.filename == str(fa_gz)

    ds = intaglio.ingest_fragments(frag, [f"BC{i}" for i in range(4)], {"chr1": 60_000}, fasta_path=fa_gz, min_leaf_count=1)
    bias = intaglio.fit_tn5_bias_model(ds, fasta_path=fa_gz)
    assert bias is not None
    el = intaglio.call_accessible_elements(ds)
    assert len(el) >= 1

    # Also test N3: Python fallback must reject invalid column-5 counts identically to C++
    bad_f = tmp_path / "bad_col5.tsv"
    bad_f.write_text("chr1\t1000\t1100\tBC0\t0\n", encoding="utf-8")
    from intaglio.fragments import _ingest_fragments_python_fallback
    with pytest.raises(ValueError, match="column 5"):
        _ingest_fragments_python_fallback(bad_f, ["BC0"], {"chr1": 60_000}, fasta_path=None, shard_dir=tmp_path / "pyfb", leaf_bp=256, min_leaf_count=1, deduplicate=False)
