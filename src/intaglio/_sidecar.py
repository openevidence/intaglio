"""Compact Zstd/NPZ/Parquet encoders & zero-dependency readers for INTAGLIO organelle & SNP pileup sidecars."""
from __future__ import annotations

import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

PathLike = Union[str, os.PathLike]

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_ZLIB_MAGIC = b"INTGZLIB"
_INTM_MAGIC = b"INTM0001"
_INTS_MAGIC = b"INTS0001"
_CHRM_CH = ("A_fwd", "C_fwd", "G_fwd", "T_fwd", "A_rev", "C_rev", "G_rev", "T_rev")
_SNP_CH = ("ref_fwd", "alt_fwd", "ref_rev", "alt_rev", "other_cnt")


def _zstd_compress(data: bytes, level: int = 1) -> bytes:
    try:
        from compression import zstd as _py_zstd  # Python 3.14+ stdlib
        return _py_zstd.compress(data, level=level)
    except Exception:
        pass
    try:
        import zstandard as _zstd
        return _zstd.ZstdCompressor(level=level).compress(data)
    except Exception:
        return _ZLIB_MAGIC + zlib.compress(data, level=6)


def _zstd_decompress(raw: bytes) -> bytes:
    if raw.startswith(_INTM_MAGIC) or raw.startswith(_INTS_MAGIC):
        return raw
    if raw.startswith(_ZLIB_MAGIC):
        return zlib.decompress(raw[len(_ZLIB_MAGIC):])
    if raw.startswith(_ZSTD_MAGIC):
        try:
            from compression import zstd as _py_zstd
            return _py_zstd.decompress(raw)
        except Exception:
            pass
        try:
            import zstandard as _zstd
            dctx = _zstd.ZstdDecompressor()
            try:
                return dctx.decompress(raw)
            except Exception:
                with dctx.stream_reader(raw) as rdr:
                    return rdr.read()
        except Exception as exc:
            raise RuntimeError(
                "Zstd-compressed INTAGLIO sidecar requires `zstandard` (`pip install zstandard`) or Python 3.14+."
            ) from exc
    raise ValueError("Unrecognized INTAGLIO sidecar header magic.")


def _parse_raw_chrm_bytes(raw: bytes) -> Dict[str, Any]:
    if len(raw) < 16 or raw[:8] != _INTM_MAGIC:
        raise ValueError("Corrupt or unrecognized INTM0001 chrM pileup payload.")
    off = 8
    (hdr_len,) = struct.unpack_from("<I", raw, off); off += 4
    if off + hdr_len + 4 > len(raw):
        raise ValueError("Truncated INTM0001 JSON header.")
    meta = json.loads(raw[off:off + hdr_len].decode("utf-8")); off += hdr_len
    (bc_len,) = struct.unpack_from("<I", raw, off); off += 4
    if off + bc_len > len(raw):
        raise ValueError("Truncated INTM0001 barcodes section.")
    bc_blob = raw[off:off + bc_len].decode("utf-8"); off += bc_len
    barcodes = np.array(bc_blob.splitlines(), dtype=object) if bc_blob else np.array([], dtype=object)
    ne = int(meta.get("n_entries", 0))
    need = ne * (4 + 2 + 4 + 8 * 2)
    if off + need != len(raw):
        raise ValueError(f"INTM0001 size mismatch: expected {off + need} bytes, got {len(raw)}.")

    bc_idx = np.frombuffer(raw, dtype="<u4", count=ne, offset=off).copy(); off += ne * 4
    cid_idx = np.frombuffer(raw, dtype="<u2", count=ne, offset=off).copy(); off += ne * 2
    pos = np.frombuffer(raw, dtype="<u4", count=ne, offset=off).copy(); off += ne * 4
    cols: Dict[str, np.ndarray] = {}
    for ch in _CHRM_CH:
        cols[ch] = np.frombuffer(raw, dtype="<u2", count=ne, offset=off).copy()
        off += ne * 2

    out: Dict[str, Any] = {
        "metadata": meta,
        "barcodes": barcodes,
        "contigs": meta.get("contigs", []),
        "barcode_idx": bc_idx,
        "contig_idx": cid_idx,
        "pos": pos,
    }
    out.update(cols)
    out["A_cnt"] = cols["A_fwd"].astype(np.uint32) + cols["A_rev"].astype(np.uint32)
    out["C_cnt"] = cols["C_fwd"].astype(np.uint32) + cols["C_rev"].astype(np.uint32)
    out["G_cnt"] = cols["G_fwd"].astype(np.uint32) + cols["G_rev"].astype(np.uint32)
    out["T_cnt"] = cols["T_fwd"].astype(np.uint32) + cols["T_rev"].astype(np.uint32)
    return out


def _parse_raw_snp_bytes(raw: bytes) -> Dict[str, Any]:
    if len(raw) < 16 or raw[:8] != _INTS_MAGIC:
        raise ValueError("Corrupt or unrecognized INTS0001 SNP pileup payload.")
    off = 8
    (hdr_len,) = struct.unpack_from("<I", raw, off); off += 4
    if off + hdr_len + 4 > len(raw):
        raise ValueError("Truncated INTS0001 JSON header.")
    meta = json.loads(raw[off:off + hdr_len].decode("utf-8")); off += hdr_len
    (bc_len,) = struct.unpack_from("<I", raw, off); off += 4
    if off + bc_len > len(raw):
        raise ValueError("Truncated INTS0001 barcodes section.")
    bc_blob = raw[off:off + bc_len].decode("utf-8"); off += bc_len
    barcodes = np.array(bc_blob.splitlines(), dtype=object) if bc_blob else np.array([], dtype=object)
    ns = int(meta.get("n_sites", 0))
    ne = int(meta.get("n_entries", 0))
    need = ns * (4 + 4 + 1 + 1) + ne * (4 + 4 + 5 * 2)
    if off + need != len(raw):
        raise ValueError(f"INTS0001 size mismatch: expected {off + need} bytes, got {len(raw)}.")

    site_cid = np.frombuffer(raw, dtype="<u4", count=ns, offset=off).copy(); off += ns * 4
    site_pos = np.frombuffer(raw, dtype="<u4", count=ns, offset=off).copy(); off += ns * 4
    site_ref = np.frombuffer(raw, dtype="<u1", count=ns, offset=off).copy(); off += ns
    site_alt = np.frombuffer(raw, dtype="<u1", count=ns, offset=off).copy(); off += ns

    bc_idx = np.frombuffer(raw, dtype="<u4", count=ne, offset=off).copy(); off += ne * 4
    site_idx = np.frombuffer(raw, dtype="<u4", count=ne, offset=off).copy(); off += ne * 4
    cols: Dict[str, np.ndarray] = {}
    for ch in _SNP_CH:
        cols[ch] = np.frombuffer(raw, dtype="<u2", count=ne, offset=off).copy()
        off += ne * 2

    out: Dict[str, Any] = {
        "metadata": meta,
        "barcodes": barcodes,
        "contig_names": meta.get("contig_names", []),
        "site_contig_idx": site_cid,
        "site_pos": site_pos,
        "site_ref": site_ref,
        "site_alt": site_alt,
        "barcode_idx": bc_idx,
        "site_idx": site_idx,
    }
    out.update(cols)
    out["ref_cnt"] = cols["ref_fwd"].astype(np.uint32) + cols["ref_rev"].astype(np.uint32)
    out["alt_cnt"] = cols["alt_fwd"].astype(np.uint32) + cols["alt_rev"].astype(np.uint32)
    return out


def finalize_sidecar_file(raw_staging_path: PathLike, final_path: PathLike, kind: str) -> int:
    """Convert raw C++ columnar staging file to final Zstd binary (default), .npz, or .parquet."""
    src = Path(raw_staging_path)
    dst = Path(final_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    low = dst.name.lower()

    if low.endswith(".npz"):
        parsed = _parse_raw_chrm_bytes(raw) if kind == "chrm" else _parse_raw_snp_bytes(raw)
        arrays = {
            "metadata_json": np.array(json.dumps(parsed["metadata"])),
            "barcodes": parsed["barcodes"].astype(str),
            "barcode_idx": parsed["barcode_idx"],
        }
        if kind == "chrm":
            arrays["contig_idx"] = parsed["contig_idx"]
            arrays["pos"] = parsed["pos"]
            for ch in _CHRM_CH:
                arrays[ch] = parsed[ch]
        else:
            arrays["site_contig_idx"] = parsed["site_contig_idx"]
            arrays["site_pos"] = parsed["site_pos"]
            arrays["site_ref"] = parsed["site_ref"]
            arrays["site_alt"] = parsed["site_alt"]
            arrays["site_idx"] = parsed["site_idx"]
            for ch in _SNP_CH:
                arrays[ch] = parsed[ch]
        tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp_dst, **arrays)
        os.replace(tmp_dst, dst)
    elif low.endswith(".parquet"):
        import pandas as pd
        parsed = _parse_raw_chrm_bytes(raw) if kind == "chrm" else _parse_raw_snp_bytes(raw)
        if kind == "chrm":
            df = pd.DataFrame({
                "barcode_idx": parsed["barcode_idx"],
                "contig_idx": parsed["contig_idx"],
                "pos": parsed["pos"],
                **{ch: parsed[ch] for ch in _CHRM_CH},
            })
        else:
            df = pd.DataFrame({
                "barcode_idx": parsed["barcode_idx"],
                "site_idx": parsed["site_idx"],
                **{ch: parsed[ch] for ch in _SNP_CH},
            })
        tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp.parquet")
        df.to_parquet(tmp_dst, index=False, compression="zstd")
        os.replace(tmp_dst, dst)
        meta_p = dst.with_suffix(dst.suffix + ".meta.json")
        meta_obj = dict(parsed["metadata"])
        meta_obj["barcodes"] = parsed["barcodes"].tolist()
        if kind == "snp":
            meta_obj["site_contig_idx"] = parsed["site_contig_idx"].tolist()
            meta_obj["site_pos"] = parsed["site_pos"].tolist()
            meta_obj["site_ref"] = parsed["site_ref"].tolist()
            meta_obj["site_alt"] = parsed["site_alt"].tolist()
        meta_p.write_text(json.dumps(meta_obj), encoding="utf-8")
    else:
        comp = _zstd_compress(raw, level=3)
        tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        tmp_dst.write_bytes(comp)
        os.replace(tmp_dst, dst)
    return int(dst.stat().st_size)


def load_chrm_pileup(path: PathLike) -> Dict[str, Any]:
    """Load an INTAGLIO chrM/plastid base-pileup sidecar (.zst / INTM0001, .npz, or .parquet)."""
    p = Path(path)
    low = p.name.lower()
    if low.endswith(".npz"):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"].item()))
            out: Dict[str, Any] = {
                "metadata": meta,
                "barcodes": z["barcodes"],
                "contigs": meta.get("contigs", []),
                "barcode_idx": z["barcode_idx"],
                "contig_idx": z["contig_idx"],
                "pos": z["pos"],
            }
            for ch in _CHRM_CH:
                out[ch] = z[ch]
            out["A_cnt"] = out["A_fwd"].astype(np.uint32) + out["A_rev"].astype(np.uint32)
            out["C_cnt"] = out["C_fwd"].astype(np.uint32) + out["C_rev"].astype(np.uint32)
            out["G_cnt"] = out["G_fwd"].astype(np.uint32) + out["G_rev"].astype(np.uint32)
            out["T_cnt"] = out["T_fwd"].astype(np.uint32) + out["T_rev"].astype(np.uint32)
            return out
    if low.endswith(".parquet"):
        import pandas as pd
        df = pd.read_parquet(p)
        meta_p = p.with_suffix(p.suffix + ".meta.json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        out = {
            "metadata": meta,
            "barcodes": np.array(meta.get("barcodes", []), dtype=object),
            "contigs": meta.get("contigs", []),
            "barcode_idx": df["barcode_idx"].to_numpy(dtype=np.uint32),
            "contig_idx": df["contig_idx"].to_numpy(dtype=np.uint16),
            "pos": df["pos"].to_numpy(dtype=np.uint32),
        }
        for ch in _CHRM_CH:
            out[ch] = df[ch].to_numpy(dtype=np.uint16)
        out["A_cnt"] = out["A_fwd"].astype(np.uint32) + out["A_rev"].astype(np.uint32)
        out["C_cnt"] = out["C_fwd"].astype(np.uint32) + out["C_rev"].astype(np.uint32)
        out["G_cnt"] = out["G_fwd"].astype(np.uint32) + out["G_rev"].astype(np.uint32)
        out["T_cnt"] = out["T_fwd"].astype(np.uint32) + out["T_rev"].astype(np.uint32)
        return out
    raw = _zstd_decompress(p.read_bytes())
    return _parse_raw_chrm_bytes(raw)


def load_snp_pileup(path: PathLike) -> Dict[str, Any]:
    """Load an INTAGLIO het-SNP allele tally sidecar (.zst / INTS0001, .npz, or .parquet)."""
    p = Path(path)
    low = p.name.lower()
    if low.endswith(".npz"):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"].item()))
            out: Dict[str, Any] = {
                "metadata": meta,
                "barcodes": z["barcodes"],
                "contig_names": meta.get("contig_names", []),
                "site_contig_idx": z["site_contig_idx"],
                "site_pos": z["site_pos"],
                "site_ref": z["site_ref"],
                "site_alt": z["site_alt"],
                "barcode_idx": z["barcode_idx"],
                "site_idx": z["site_idx"],
            }
            for ch in _SNP_CH:
                out[ch] = z[ch]
            out["ref_cnt"] = out["ref_fwd"].astype(np.uint32) + out["ref_rev"].astype(np.uint32)
            out["alt_cnt"] = out["alt_fwd"].astype(np.uint32) + out["alt_rev"].astype(np.uint32)
            return out
    if low.endswith(".parquet"):
        import pandas as pd
        df = pd.read_parquet(p)
        meta_p = p.with_suffix(p.suffix + ".meta.json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        out = {
            "metadata": meta,
            "barcodes": np.array(meta.get("barcodes", []), dtype=object),
            "contig_names": meta.get("contig_names", []),
            "site_contig_idx": np.array(meta.get("site_contig_idx", []), dtype=np.uint32),
            "site_pos": np.array(meta.get("site_pos", []), dtype=np.uint32),
            "site_ref": np.array(meta.get("site_ref", []), dtype=np.uint8),
            "site_alt": np.array(meta.get("site_alt", []), dtype=np.uint8),
            "barcode_idx": df["barcode_idx"].to_numpy(dtype=np.uint32),
            "site_idx": df["site_idx"].to_numpy(dtype=np.uint32),
        }
        for ch in _SNP_CH:
            out[ch] = df[ch].to_numpy(dtype=np.uint16)
        out["ref_cnt"] = out["ref_fwd"].astype(np.uint32) + out["ref_rev"].astype(np.uint32)
        out["alt_cnt"] = out["alt_fwd"].astype(np.uint32) + out["alt_rev"].astype(np.uint32)
        return out
    raw = _zstd_decompress(p.read_bytes())
    return _parse_raw_snp_bytes(raw)
