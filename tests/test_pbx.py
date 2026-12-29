"""Self-contained tests for zero-dependency PBX v1 (.pbx) ingestion."""
from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import intaglio
from intaglio._pbx import CODEC_DEFLATE, ESCAPE, HEADER, MAGIC, PbxError, PbxReader, is_pbx_source


def _shuffle(arr: np.ndarray) -> bytes:
    b = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return b.tobytes()
    return np.ascontiguousarray(b.reshape(-1, w).T).tobytes()


def _deflate_raw(raw: bytes) -> bytes:
    c = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return c.compress(raw) + c.flush()


def _encode_shards(mat: sp.csr_matrix, lut_map: dict[float, int], row_chunk: int, index_width: int) -> tuple[dict, list[bytes]]:
    n_rows = mat.shape[0]
    starts = [0]
    offsets, sizes, raws, values_n, crcs = [], [], [], [], []
    blobs: list[bytes] = []
    dt_idx = np.dtype("<u2") if index_width == 2 else np.dtype("<u4")
    pos = 0
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(n_rows, r0 + row_chunk)
        sub = mat[r0:r1].tocsr()
        sub.sort_indices()
        row_sizes = np.diff(sub.indptr).astype("<u4")
        idx = sub.indices.astype(dt_idx)
        gaps = np.empty_like(idx)
        if idx.size:
            gaps[0] = idx[0]
            gaps[1:] = idx[1:] - idx[:-1]
        vals = sub.data.astype("<f4")
        codes = np.empty(vals.size, dtype=np.uint8)
        escapes = []
        for k, v in enumerate(vals):
            fv = float(v)
            if fv in lut_map:
                codes[k] = lut_map[fv]
            else:
                codes[k] = ESCAPE
                escapes.append(fv)
        esc_arr = np.asarray(escapes, dtype="<f4")
        raw = _shuffle(row_sizes) + _shuffle(gaps) + codes.tobytes() + (_shuffle(esc_arr) if esc_arr.size else b"")
        packed = _deflate_raw(raw)
        starts.append(r1)
        offsets.append(pos)
        sizes.append(len(packed))
        raws.append(len(raw))
        values_n.append(int(vals.size))
        crcs.append(zlib.crc32(packed) & 0xFFFFFFFF)
        pad = (-len(packed)) & 7
        blobs.append(packed + b"\x00" * pad)
        pos += len(packed) + pad
    spec = {
        "codec": CODEC_DEFLATE,
        "index_width": index_width,
        "start": starts,
        "offset": offsets,
        "size": sizes,
        "raw": raws,
        "values": values_n,
        "crc": crcs,
    }
    return spec, blobs


def _write_synthetic_pbx(
    path: Path,
    X: sp.csr_matrix,
    feat_names: list[str],
    barcodes: list[str],
    *,
    meta: dict,
    flags: int = 0,
    obs_cat: dict[str, list[str]] | None = None,
    latent: np.ndarray | None = None,
) -> Path:
    X = X.tocsr().astype(np.float32)
    n_cells, n_genes = X.shape
    uniq_vals = sorted({float(v) for v in X.data})[:254]
    lut = np.asarray(uniq_vals, dtype="<f4")
    lut_map = {float(v): i for i, v in enumerate(lut)}

    blocks_meta = []
    data_chunks: list[bytes] = []
    cur_off = 0

    def _add_block(name: str, btype: str, arrays_spec: list[dict], raw: bytes, extra: dict | None = None):
        nonlocal cur_off
        packed = _deflate_raw(raw)
        b_ent = {
            "name": name,
            "type": btype,
            "codec": CODEC_DEFLATE,
            "offset": cur_off,
            "size": len(packed),
            "raw": len(raw),
            "crc": zlib.crc32(packed) & 0xFFFFFFFF,
            "arrays": arrays_spec,
        }
        if extra:
            b_ent.update(extra)
        blocks_meta.append(b_ent)
        pad = (-len(packed)) & 7
        data_chunks.append(packed + b"\x00" * pad)
        cur_off += len(packed) + pad

    bc_raw = "\n".join(barcodes).encode("utf-8")
    _add_block("cell/barcode", "cell", [{"name": "barcode", "dtype": "utf8", "shape": [n_cells], "at": 0, "bytes": len(bc_raw)}], bc_raw)
    gn_raw = "\n".join(feat_names).encode("utf-8")
    _add_block("gene/name", "gene", [{"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn_raw)}], gn_raw)
    if obs_cat:
        for col, vals in obs_cat.items():
            cats = sorted(set(vals))
            c2i = {c: i for i, c in enumerate(cats)}
            codes = np.asarray([c2i[v] for v in vals], dtype=np.uint8)
            _add_block(f"cell/{col}", "cell", [{"name": col, "dtype": "u8", "shape": [n_cells], "at": 0, "bytes": codes.nbytes}], codes.tobytes(), {"categories": cats})
    if latent is not None:
        lat = np.ascontiguousarray(latent, dtype="<f4")
        raw_l = _shuffle(lat.ravel())
        _add_block("latent", "latent", [{"name": "latent", "dtype": "f32", "shape": list(lat.shape), "filter": "shuffle", "at": 0, "bytes": len(raw_l)}], raw_l)
        flags |= 4

    g_spec, g_blobs = _encode_shards(X.T.tocsr(), lut_map, row_chunk=64, index_width=2 if n_cells <= 65535 else 4)
    g_spec["offset"] = [o + cur_off for o in g_spec["offset"]]
    for bl in g_blobs:
        data_chunks.append(bl)
        cur_off += len(bl)

    c_spec, c_blobs = _encode_shards(X, lut_map, row_chunk=128, index_width=2 if n_genes <= 65535 else 4)
    c_spec["offset"] = [o + cur_off for o in c_spec["offset"]]
    for bl in c_blobs:
        data_chunks.append(bl)
        cur_off += len(bl)

    directory = {
        "format": "pbx",
        "version": 1,
        "meta": meta,
        "blocks": blocks_meta,
        "counts": {
            "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "genes": g_spec,
            "cells": c_spec,
        },
    }
    dir_raw = json.dumps(directory).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_pad = (-len(dir_packed)) & 7
    data_offset = 64 + len(dir_packed) + dir_pad
    data_blob = b"".join(data_chunks)
    file_len = data_offset + len(data_blob)
    hdr_no_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, 1, 64, flags, n_cells, n_genes,
        64, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
        data_offset, file_len, min(file_len, 256 * 1024),
    )
    hdr_crc = zlib.crc32(hdr_no_crc) & 0xFFFFFFFF
    header = HEADER.pack(
        MAGIC, 1, 64, flags, n_cells, n_genes,
        64, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
        data_offset, file_len, min(file_len, 256 * 1024), hdr_crc,
    )
    path.write_bytes(header + dir_packed + (b"\x00" * dir_pad) + data_blob)
    return path


def test_pbx_atac_intervals_end_to_end_embedding_da_and_fallback_parity(tmp_path: Path):
    """ATAC .pbx with genomic interval names runs seamlessly through from_pbx, from_anndata,
    fit_embedding, differential_accessibility, and matches deflate-raw gene-shard fallback bit-for-bit."""
    rng = np.random.default_rng(20261)
    n_cells, n_feats = 160, 240
    rates = np.full((n_cells, n_feats), 0.15, dtype=np.float64)
    rates[:80, :40] += 1.6
    rates[80:, 40:80] += 1.6
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    feat_names = [f"chr1:{1000 + i * 512}-{1512 + i * 512}" for i in range(n_feats)]
    barcodes = [f"CELL_{i:04d}" for i in range(n_cells)]
    batches = ["B0" if (i % 2 == 0) else "B1" for i in range(n_cells)]
    lat = rng.normal(size=(n_cells, 6)).astype(np.float32)

    pbx_path = _write_synthetic_pbx(
        tmp_path / "atac_intervals.pbx", X, feat_names, barcodes,
        meta={"modality": "atac", "species": "homo_sapiens", "matrix": "counts"},
        obs_cat={"batch": batches},
        latent=lat,
    )
    assert is_pbx_source(pbx_path)
    assert is_pbx_source(str(pbx_path))

    with PbxReader(pbx_path) as r:
        Xc = r.read_counts_csr(force_gene_fallback=False)
        Xg = r.read_counts_csr(force_gene_fallback=True)
        assert (Xc - X).nnz == 0
        assert (Xg - X).nnz == 0
        assert np.array_equal(r.latent(), lat)

    ds = intaglio.from_pbx(pbx_path, batch_key="batch", min_leaf_count=1)
    ds_auto = intaglio.from_anndata(pbx_path, batch_key="batch", min_leaf_count=1)
    assert ds.X_leaf.shape == (n_cells, n_feats)
    assert ds.chroms == ["chr1"] and int(ds.leaf_start_bp[0]) == 1000 and int(ds.leaf_width_bp[0]) == 512
    assert ds.pbx_meta["modality"] == "atac"
    assert ds.pbx_latent is not None and ds.pbx_latent.shape == (n_cells, 6)
    assert (ds.X_leaf - ds_auto.X_leaf).nnz == 0

    emb = intaglio.fit_embedding(pbx_path, device="cpu", seed=0)
    assert emb.k_star >= 1 and emb.embedding.shape[0] == n_cells
    gA = np.arange(n_cells) < 80
    da = intaglio.differential_accessibility(pbx_path, gA, ~gA, alpha=0.05, seed=0)
    assert int(da["significant"].sum()) >= 30

    runner = intaglio.Intaglio(device="cpu", seed=0)
    ds_api = runner.from_pbx(pbx_path, min_leaf_count=1)
    assert ds_api.X_leaf.shape[0] == n_cells and runner.dataset is ds_api


def test_pbx_flag8_gene_activity_and_rna_pbx_linking(tmp_path: Path):
    """Flag-8 gene-activity .pbx (non-interval gene symbols) ingests cleanly, and RNA .pbx
    works directly as `rna_counts` in link_enhancers_to_genes()."""
    rng = np.random.default_rng(20262)
    n_cells, n_genes = 120, 40
    X_ga = sp.csr_matrix(rng.uniform(0.0, 3.0, size=(n_cells, n_genes)).astype(np.float32))
    genes = [f"GENE{i}" for i in range(n_genes)]
    bcs = [f"BC_{i:03d}" for i in range(n_cells)]
    ga_path = _write_synthetic_pbx(
        tmp_path / "atac_ga.pbx", X_ga, genes, bcs,
        meta={"modality": "atac", "matrix": "gene activity"},
        flags=8,
    )
    ds_ga = intaglio.from_pbx(ga_path, min_leaf_count=1)
    assert ds_ga.pbx_flags == 8
    assert ds_ga.gene_names == genes
    assert ds_ga.chroms == ["chr_pbx"]

    n_enh = 80
    z_state = rng.normal(size=n_cells)
    X_atac = sp.csr_matrix(rng.poisson(np.exp(0.5 * np.outer(z_state, rng.normal(size=n_enh))) * 0.4).astype(np.float32))
    ds_atac = intaglio.from_tile_matrix(
        X_atac,
        ["chr1"] * 40 + ["chr2"] * 40,
        np.r_[np.arange(40) * 5000, np.arange(40) * 5000],
        np.full(n_enh, 500, dtype=np.int32),
        barcodes=bcs,
        min_leaf_count=1,
    )
    X_rna = sp.csr_matrix(rng.poisson(np.exp(0.6 * np.outer(z_state, np.ones(12))) * 1.5).astype(np.float32))
    rna_genes = [f"G{i}" for i in range(12)]
    rna_pbx = _write_synthetic_pbx(
        tmp_path / "rna.pbx", X_rna, rna_genes, bcs,
        meta={"modality": "rna", "matrix": "molecule counts"},
    )
    tss_df = pd.DataFrame({
        "gene_name": rna_genes,
        "chrom": ["chr1"] * 6 + ["chr2"] * 6,
        "tss": [10_000 + i * 20_000 for i in range(6)] + [10_000 + i * 20_000 for i in range(6)],
    })
    links = intaglio.link_enhancers_to_genes(ds_atac, tss_df, rna_counts=rna_pbx, alpha=0.05, seed=0)
    assert isinstance(links, pd.DataFrame) and "p_link" in links.columns


def test_pbx_crc32_and_truncation_rejection(tmp_path: Path):
    """Corrupted header/directory/block CRC-32 and truncated .pbx files must raise PbxError."""
    X = sp.csr_matrix(np.eye(16, dtype=np.float32))
    p = _write_synthetic_pbx(
        tmp_path / "good.pbx", X, [f"G{i}" for i in range(16)], [f"C{i}" for i in range(16)],
        meta={"modality": "rna"},
    )
    raw = bytearray(p.read_bytes())

    bad_hdr = tmp_path / "bad_hdr.pbx"
    b1 = bytearray(raw); b1[12] ^= 0x01; bad_hdr.write_bytes(b1)
    with pytest.raises(PbxError, match="header CRC-32"):
        PbxReader(bad_hdr)

    bad_dir = tmp_path / "bad_dir.pbx"
    b2 = bytearray(raw); b2[70] ^= 0xFF; bad_dir.write_bytes(b2)
    with pytest.raises(PbxError, match="directory CRC-32"):
        PbxReader(bad_dir)

    bad_blk = tmp_path / "bad_blk.pbx"
    b3 = bytearray(raw); b3[-10] ^= 0xFF; bad_blk.write_bytes(b3)
    with pytest.raises(PbxError, match="CRC-32"):
        with PbxReader(bad_blk) as r:
            r.read_counts_csr(force_gene_fallback=False)

    trunc = tmp_path / "trunc.pbx"
    trunc.write_bytes(raw[:40])
    with pytest.raises(PbxError):
        PbxReader(trunc)




def _write_custom_pbx(
    path: Path,
    *,
    n_cells: int,
    n_genes: int,
    nnz: int,
    flags: int = 0,
    dict_vals: np.ndarray | None = None,
    cell_shard_raw: bytes | None = None,
    gene_shard_raw: bytes | None = None,
    cell_starts: list[int] | None = None,
    gene_starts: list[int] | None = None,
    index_width: int = 4,
    extra_blocks: list[tuple[dict, bytes]] | None = None,
    override_file_length: int | None = None,
) -> Path:
    """Low-level PBX1 writer matching exact PBX1 directory keys for hostile/edge-case tests."""
    import base64
    from intaglio._pbx import CODEC_DEFLATE, HEADER, HEADER_LENGTH, MAGIC, VERSION

    def _deflate(raw: bytes) -> bytes:
        co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
        return co.compress(raw) + co.flush()

    blocks_meta: list[dict] = []
    payloads: list[bytes] = []
    cur = 0

    def _add_blk(name: str, arrays: list[dict], raw: bytes, extra: dict | None = None) -> None:
        nonlocal cur
        comp = _deflate(raw)
        entry = {
            "name": name, "codec": CODEC_DEFLATE,
            "offset": cur, "size": len(comp), "raw": len(raw),
            "crc": zlib.crc32(comp) & 0xFFFFFFFF,
            "arrays": arrays,
        }
        if extra:
            entry.update(extra)
        blocks_meta.append(entry)
        payloads.append(comp)
        cur += len(comp)

    bc = "\n".join(f"C{i}" for i in range(n_cells)).encode("utf-8")
    _add_blk("cell/barcode", [{"name": "barcode", "dtype": "utf8", "shape": [n_cells], "at": 0, "bytes": len(bc)}], bc)
    gn = "\n".join(f"G{j}" for j in range(n_genes)).encode("utf-8")
    _add_blk("gene/name", [{"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn)}], gn)
    _add_blk("gene/id", [{"name": "id", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn)}], gn)
    if extra_blocks:
        for bm, braw in extra_blocks:
            comp = _deflate(braw)
            e = dict(bm)
            e.update({
                "codec": CODEC_DEFLATE, "offset": cur, "size": len(comp),
                "raw": len(braw), "crc": zlib.crc32(comp) & 0xFFFFFFFF,
            })
            blocks_meta.append(e)
            payloads.append(comp)
            cur += len(comp)

    dv = np.array([1.0, 2.0], dtype="<f4") if dict_vals is None else np.asarray(dict_vals, dtype="<f4")
    counts_sec: dict = {"dictionary": base64.b64encode(dv.tobytes()).decode("ascii")}
    if cell_shard_raw is not None:
        ccomp = _deflate(cell_shard_raw)
        counts_sec["cells"] = {
            "codec": CODEC_DEFLATE,
            "index_width": index_width,
            "start": cell_starts if cell_starts is not None else [0, n_cells],
            "offset": [cur],
            "size": [len(ccomp)],
            "raw": [len(cell_shard_raw)],
            "crc": [zlib.crc32(ccomp) & 0xFFFFFFFF],
            "values": [nnz],
        }
        payloads.append(ccomp)
        cur += len(ccomp)
    if gene_shard_raw is not None:
        gcomp = _deflate(gene_shard_raw)
        counts_sec["genes"] = {
            "codec": CODEC_DEFLATE,
            "index_width": index_width,
            "start": gene_starts if gene_starts is not None else [0, n_genes],
            "offset": [cur],
            "size": [len(gcomp)],
            "raw": [len(gene_shard_raw)],
            "crc": [zlib.crc32(gcomp) & 0xFFFFFFFF],
            "values": [nnz],
        }
        payloads.append(gcomp)
        cur += len(gcomp)

    raw_dir = json.dumps({"meta": {"modality": "atac"}, "blocks": blocks_meta, "counts": counts_sec}, separators=(",", ":")).encode("utf-8")
    comp_dir = _deflate(raw_dir)
    data_off = HEADER_LENGTH + len(comp_dir)
    body = b"".join(payloads)
    file_len = (data_off + len(body)) if override_file_length is None else override_file_length
    dir_crc = zlib.crc32(comp_dir) & 0xFFFFFFFF
    hdr_no_crc = HEADER.pack(
        MAGIC, VERSION, 0, flags, n_cells, n_genes,
        HEADER_LENGTH, len(comp_dir), len(raw_dir), dir_crc,
        data_off, file_len, data_off, 0,
    )
    hdr_crc = zlib.crc32(hdr_no_crc[:-4]) & 0xFFFFFFFF
    hdr = hdr_no_crc[:-4] + struct.pack("<I", hdr_crc)
    path.write_bytes(hdr + comp_dir + body)
    return path


def test_pbx_hostile_validation_gene_svg_http_and_proteomics_sync(tmp_path: Path):
    """Regression suite for hostile .pbx safety, gene/svg, HTTP(S) Range, proteomics NaN, and gene_names sync."""
    import http.server
    import threading
    from intaglio._pbx import PbxError, PbxReader, is_pbx_source

    def _shuf(arr: np.ndarray) -> bytes:
        b = np.frombuffer(arr.tobytes(), dtype=np.uint8)
        w = arr.dtype.itemsize
        return b.reshape(-1, w).T.tobytes() if w > 1 else b.tobytes()

    # 1. Hostile uint32 0x80000000 index in BOTH gene shard & cell chunk must raise PbxError (never SIGSEGV / corrupt CSR)
    raw_wrap = (
        _shuf(np.array([1, 0, 0, 0], dtype="<u4"))
        + _shuf(np.array([0x80000000], dtype="<u4"))
        + np.array([255], dtype=np.uint8).tobytes()
        + _shuf(np.array([1.0], dtype="<f4"))
    )
    p_gwrap = _write_custom_pbx(tmp_path / "gwrap.pbx", n_cells=4, n_genes=4, nnz=1, gene_shard_raw=raw_wrap)
    with PbxReader(p_gwrap) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr(force_gene_fallback=True)
    p_cwrap = _write_custom_pbx(tmp_path / "cwrap.pbx", n_cells=4, n_genes=4, nnz=1, cell_shard_raw=raw_wrap)
    with PbxReader(p_cwrap) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr()

    # 2. Incomplete starts, dictionary > 256, truncated file_length, OOB category code -> PbxError
    p_starts = _write_custom_pbx(
        tmp_path / "bad_starts.pbx", n_cells=4, n_genes=4, nnz=0,
        cell_shard_raw=_shuf(np.zeros(2, dtype="<u4")), cell_starts=[0, 2],
    )
    with PbxReader(p_starts) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr()

    p_dict = _write_custom_pbx(
        tmp_path / "big_dict.pbx", n_cells=4, n_genes=4, nnz=0,
        dict_vals=np.arange(300, dtype=np.float32),
        cell_shard_raw=_shuf(np.zeros(4, dtype="<u4")),
    )
    with pytest.raises(PbxError):
        PbxReader(p_dict)

    p_eof = _write_custom_pbx(
        tmp_path / "short_eof.pbx", n_cells=4, n_genes=4, nnz=0,
        cell_shard_raw=_shuf(np.zeros(4, dtype="<u4")), override_file_length=999_999,
    )
    with pytest.raises(PbxError):
        PbxReader(p_eof)

    oob_cat_raw = np.array([0, 99, 1, 0], dtype=np.uint8).tobytes()
    p_oob_cat = _write_custom_pbx(
        tmp_path / "oob_cat.pbx", n_cells=4, n_genes=4, nnz=0,
        cell_shard_raw=_shuf(np.zeros(4, dtype="<u4")),
        extra_blocks=[({
            "name": "cell/cluster",
            "categories": ["T", "B"],
            "arrays": [{"name": "codes", "dtype": "u8", "shape": [4], "at": 0, "bytes": len(oob_cat_raw)}],
        }, oob_cat_raw)],
    )
    with PbxReader(p_oob_cat) as r:
        with pytest.raises(PbxError):
            r.cell_column("cluster")

    # 3. Missing categorical code -1 -> None in to_dict, gene/svg categories decoded to strings,
    #    and canonical 7 held-back blocks filtered cleanly!
    neg1_raw = np.array([0, -1, 1, 0], dtype=np.int8).tobytes()
    svg_q = np.array([0.01, 0.5, 0.02, 0.9], dtype="<f4").tobytes()
    svg_c = np.array([0, 2, 1, 3], dtype=np.uint8).tobytes()
    hb_raw = np.array([0.1, 0.2, 0.3, 0.4], dtype="<f4").tobytes()
    p_meta = _write_custom_pbx(
        tmp_path / "meta_svg.pbx", n_cells=4, n_genes=4, nnz=0,
        cell_shard_raw=_shuf(np.zeros(4, dtype="<u4")),
        extra_blocks=[
            ({
                "name": "cell/group",
                "categories": ["A", "B"],
                "arrays": [{"name": "codes", "dtype": "i8", "shape": [4], "at": 0, "bytes": len(neg1_raw)}],
            }, neg1_raw),
            ({
                "name": "gene/svg",
                "categories": ["domain_gradient", "focal_hotspot", "non_svg", "periodic_striated"],
                "arrays": [
                    {"name": "qval", "dtype": "f32", "shape": [4], "at": 0, "bytes": len(svg_q)},
                    {"name": "category", "dtype": "u8", "shape": [4], "at": len(svg_q), "bytes": len(svg_c)},
                ],
            }, svg_q + svg_c),
            ({
                "name": "cell/pseudotime",
                "arrays": [{"name": "values", "dtype": "f32", "shape": [4], "at": 0, "bytes": len(hb_raw)}],
            }, hb_raw),
        ],
    )
    with PbxReader(p_meta) as r:
        assert "cell/pseudotime" not in r.blocks
        d = r.to_dict(load_counts=False)
        assert list(d["obs"]["group"]) == ["A", None, "B", "A"]
        assert list(d["var"]["svg_category"]) == [
            "domain_gradient", "non_svg", "focal_hotspot", "periodic_striated"
        ]

    # 4. Uppercase HTTP:// URL + strict HTTP 206 Range enforcement (reject 200 OK ignoring Range)
    X_ok = sp.csr_matrix(np.array([[2, 0, 1, 0], [0, 3, 0, 1], [1, 2, 0, 0], [0, 0, 2, 1]], dtype=np.float32))
    p_http = _write_synthetic_pbx(tmp_path / "good_http.pbx", X_ok, ["chr1:100-600", "chr1:700-1200", "chr2:100-600", "chr2:700-1200"], ["C0", "C1", "C2", "C3"], meta={"modality": "atac"})
    payload_bytes = p_http.read_bytes()

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/ignore_range.pbx":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
                return
            rng = self.headers.get("Range", "")
            a, b = [int(x) for x in rng.replace("bytes=", "").split("-")]
            chunk = payload_bytes[a : b + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        upper_url = f"HTTP://127.0.0.1:{port}/good_http.pbx"
        assert is_pbx_source(upper_url)
        with PbxReader(upper_url) as r:
            assert r.read_counts_csr().nnz == X_ok.nnz
        bad_range_url = f"http://127.0.0.1:{port}/ignore_range.pbx"
        with PbxReader(bad_range_url) as r:
            with pytest.raises(PbxError):
                r._source.read(64, 32)
    finally:
        srv.shutdown()
        srv.server_close()

    # 5. Proteomics NaN & negative-integer matrices + ds.gene_names sync across filtering, sorting, and load_counts=False
    X_prot = sp.csr_matrix(np.array([
        [np.nan, -2.0, 3.0, 4.0],
        [2.5, -1.0, 0.0, 5.0],
        [1.0, 0.0, 4.0, 0.0],
        [3.0, 0.0, 0.0, 2.0],
    ], dtype=np.float32))
    g_rev = ["chr2:5000-5500", "chr2:1000-1500", "chr1:5000-5500", "chr1:1000-1500"]
    p_prot = _write_synthetic_pbx(tmp_path / "prot_nan.pbx", X_prot, g_rev, ["C0", "C1", "C2", "C3"], meta={"modality": "proteomics"})
    ds_prot = intaglio.from_pbx(p_prot, min_leaf_count=2)
    assert ds_prot.pbx_raw_X is not None and int(np.isnan(ds_prot.pbx_raw_X.data).sum()) == 1
    assert len(ds_prot.gene_names) == ds_prot.X_leaf.shape[1] == 3
    assert ds_prot.gene_names == ["chr1:1000-1500", "chr1:5000-5500", "chr2:5000-5500"]
    assert ds_prot.pbx_raw_gene_names == g_rev

    ds_nocnt = intaglio.from_pbx(p_prot, load_counts=False)
    assert len(ds_nocnt.gene_names) == ds_nocnt.X_leaf.shape[1] == 0


def test_pbx_missing_shard_codec_or_index_width_raises_pbx_error(tmp_path: Path):
    """Malformed counts.cells or counts.genes missing codec/index_width must raise PbxError cleanly."""
    from intaglio._pbx import PbxError, PbxReader

    X = sp.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.float32))
    p = _write_synthetic_pbx(tmp_path / "valid.pbx", X, ["G0", "G1"], ["C0", "C1"], meta={"modality": "atac"})
    with PbxReader(p) as r:
        for sec, key, kw in (
            ("cells", "codec", {}),
            ("cells", "index_width", {}),
            ("genes", "codec", {"force_gene_fallback": True}),
            ("genes", "index_width", {"force_gene_fallback": True}),
        ):
            saved = r.directory["counts"][sec].pop(key)
            try:
                with pytest.raises(PbxError):
                    r.read_counts_csr(**kw)
            finally:
                r.directory["counts"][sec][key] = saved
