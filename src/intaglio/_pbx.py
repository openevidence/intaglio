"""Zero-dependency reader for PBX v1 (.pbx) cell files.

Implements the PBX1 v1 binary specification using only Python's standard
library (`zlib`, `struct`, `json`, `base64`, `urllib.request`) plus `numpy`
(with optional `scipy.sparse`, `anndata`/`pandas`, and `zstandard`/`compression.zstd`).

Hardening guarantees:
- Works identically on local paths (`str | os.PathLike`) and HTTP(S) Range URLs
  (case-insensitive scheme detection; enforces HTTP 206 Partial Content for offset > 0).
- Verifies header, directory, and block CRC-32 checksums, local file_length,
  array bounds, categorical code bounds (`-1` missing -> None/NaN), dictionary
  size <= 256, monotonic shard starts, shard byte lengths, sizes.sum() == nnz,
  and unsigned uint16/uint32 index bounds (< axis_limit and < 2^31) before casting
  to int32.
- Streams cell chunks via Zstandard when available, and automatically falls back
  to pure-stdlib deflate-raw gene shards for bit-identical counts.
"""
from __future__ import annotations

import base64
import json
import os
import struct
import urllib.error
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024
INT32_MAX_U = (1 << 31) - 1

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "cell/flow", "cell/branch", "cell/fates",
    "cell/fate_entropy", "cell/cyclic_phase", "cell/growth_rate",
    "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate",
})


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `.pbx` file path, `.pbx` HTTP(S) URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # type: ignore[import-not-found]
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Negative raw_size {raw_size}")
    try:
        if codec == CODEC_NONE:
            out = bytes(data)
        elif codec == CODEC_DEFLATE:
            out = zlib.decompress(data, -15, raw_size or 1)
        elif codec == CODEC_ZSTD:
            out = None
            try:
                from compression import zstd as _py_zstd  # type: ignore[import-not-found]
                out = _py_zstd.decompress(data)
            except ImportError:
                pass
            except Exception as exc:
                raise PbxError(f"Zstandard decompression failed: {exc}") from exc
            if out is None:
                try:
                    import zstandard
                except ImportError as exc:
                    raise PbxError(
                        "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                        "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                        "which falls back automatically to deflate-raw gene shards."
                    ) from exc
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
        else:
            raise PbxError(f"Unsupported .pbx codec {codec}")
    except PbxError:
        raise
    except Exception as exc:
        raise PbxError(f"Decompression failed (codec={codec}): {exc}") from exc
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    if (buf.size % w) != 0:
        raise PbxError(f"Shuffled buffer byte size {buf.size} not divisible by {w}")
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    if not isinstance(spec, dict):
        raise PbxError("Malformed array specification in directory")
    try:
        at = int(spec["at"])
        size = int(spec["bytes"])
        dtype_name = str(spec["dtype"])
        shape = spec["shape"]
    except (KeyError, TypeError, ValueError) as exc:
        raise PbxError(f"Incomplete array specification: {exc}") from exc
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"Array slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    if not isinstance(shape, (list, tuple)) or any(int(s) < 0 for s in shape):
        raise PbxError(f"Invalid array shape {shape!r}")
    shape_t = tuple(int(s) for s in shape)
    if dtype_name == "utf8":
        if len(shape_t) < 1:
            raise PbxError("UTF-8 array missing length in shape")
        n = shape_t[0]
        try:
            out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        except UnicodeDecodeError as exc:
            raise PbxError(f"Invalid UTF-8 string table: {exc}") from exc
        if len(out) != n:
            raise PbxError(f"{spec.get('name', 'utf8')}: decoded {len(out)} strings, expected {n}")
        return out
    if dtype_name not in DTYPES:
        raise PbxError(f"Unknown PBX array dtype {dtype_name!r}")
    dt = np.dtype(DTYPES[dtype_name])
    if (size % dt.itemsize) != 0:
        raise PbxError(f"Array byte size {size} not divisible by itemsize {dt.itemsize}")
    expected_elems = 1
    for s in shape_t:
        expected_elems *= s
    if (size // dt.itemsize) != expected_elems:
        raise PbxError(f"Array element count {size // dt.itemsize} != shape product {expected_elems}")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape_t).copy()


def _decode_categorical(arr: np.ndarray, categories: Any, *, as_pandas: bool = False) -> Any:
    if not isinstance(categories, list):
        raise PbxError("Malformed categories table in directory")
    if not isinstance(arr, np.ndarray) or not np.issubdtype(arr.dtype, np.integer):
        raise PbxError(f"Categorical codes must be integer array, got {getattr(arr, 'dtype', type(arr))}")
    n_cats = len(categories)
    if arr.size > 0:
        lo = int(arr.min())
        hi = int(arr.max())
        if lo < -1 or hi >= n_cats:
            raise PbxError(f"Categorical code out of bounds [{lo}, {hi}] for {n_cats} categories")
    if as_pandas:
        import pandas as pd
        return pd.Categorical.from_codes(arr.astype(np.int64, copy=False), categories)
    if n_cats == 0:
        return np.full(arr.shape, None, dtype=object)
    lut = np.asarray(categories, dtype=object)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=object)
    if int(arr.min()) >= 0:
        return lut[arr]
    out = np.empty(arr.shape, dtype=object)
    valid = arr >= 0
    out[valid] = lut[arr[valid]]
    out[~valid] = None
    return out


def _validate_starts(starts: Any, total: int, label: str) -> list[int]:
    if not isinstance(starts, list) or len(starts) < 2:
        raise PbxError(f"Invalid {label} starts list")
    try:
        vals = [int(x) for x in starts]
    except (TypeError, ValueError) as exc:
        raise PbxError(f"Non-integer {label} starts: {exc}") from exc
    if vals[0] != 0 or vals[-1] != total:
        raise PbxError(f"Incomplete {label} starts: expected 0..{total}, got {vals[0]}..{vals[-1]}")
    for i in range(len(vals) - 1):
        if vals[i] < 0 or vals[i + 1] < vals[i]:
            raise PbxError(f"Non-monotonic {label} starts at index {i}")
    return vals


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, axis_limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0:
        raise PbxError(f"Negative shard dimensions rows={rows}, nnz={nnz}")
    if width not in (2, 4):
        raise PbxError(f"Unsupported shard index width {width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if b.size < q + nnz:
        raise PbxError(f"Truncated shard payload: {b.size} < {q + nnz} bytes")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.uint64)) != nnz:
        raise PbxError(f"Shard row-size sum {int(sizes.sum(dtype=np.uint64))} != declared nnz {nnz}")
    if nnz == 0:
        if b.size != q:
            raise PbxError(f"Unexpected trailing bytes in empty shard: {b.size} != {q}")
        return sizes, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    max_idx = int(index.max())
    if max_idx >= axis_limit or max_idx > INT32_MAX_U:
        raise PbxError(f"Shard index {max_idx} out of bounds for axis limit {axis_limit}")
    idx_i32 = index.astype(np.int32)

    codes = b[q : q + nnz]
    esc_mask = codes == ESCAPE
    n_esc = int(esc_mask.sum())
    expected_bytes = q + nnz + 4 * n_esc
    if b.size != expected_bytes:
        raise PbxError(f"Shard escape-tail byte length {b.size} != expected {expected_bytes}")
    values = lut[codes].copy()
    if n_esc > 0:
        values[esc_mask] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, idx_i32, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")
        self.size: int | None = os.fstat(self._fh.fileno()).st_size

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise PbxError(f"Negative read bounds offset={offset}, length={length}")
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self.size: int | None = None

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise PbxError(f"Negative HTTP Range bounds offset={offset}, length={length}")
        if length == 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", None)
                if offset > 0 and status != 206:
                    raise PbxError(
                        f"HTTP Range request at offset {offset} returned status {status} (expected 206)"
                    )
                if status not in (200, 206, None):
                    raise PbxError(f"Unexpected HTTP status {status} reading {self.url}")
                return resp.read(length)
        except PbxError:
            raise
        except (urllib.error.URLError, OSError) as exc:
            raise PbxError(f"HTTP Range request failed for {self.url}: {exc}") from exc

    def close(self) -> None:
        pass


class PbxReader:
    """Zero-dependency reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source: _FileSource | _HttpRangeSource = (
            _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        )
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.n_cells < 0 or self.n_genes < 0 or self.n_cells > INT32_MAX_U or self.n_genes > INT32_MAX_U:
                raise PbxError(f"Invalid PBX matrix dimensions ({self.n_cells}, {self.n_genes})")
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if self._source.size is not None and self._source.size < self.file_length:
                raise PbxError(
                    f"Truncated .pbx file: actual size {self._source.size} < header file_length {self.file_length}"
                )
            if dir_offset < HEADER_LENGTH or dir_length == 0 or dir_offset + dir_length > self.file_length:
                raise PbxError("PBX directory offsets out of bounds")
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            try:
                directory = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PbxError(f"Corrupt PBX JSON directory: {exc}") from exc
            if not isinstance(directory, dict):
                raise PbxError("PBX directory must be a JSON object")
            self.directory: dict[str, Any] = directory
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            if isinstance(self.meta.get("flow"), dict):
                self.meta.pop("flow", None)
            blocks_raw = self.directory.get("blocks", [])
            if not isinstance(blocks_raw, list):
                raise PbxError("Malformed blocks list in PBX directory")
            self.blocks: dict[str, dict[str, Any]] = {}
            for b in blocks_raw:
                if not isinstance(b, dict) or "name" not in b:
                    raise PbxError("Malformed block entry in PBX directory")
                bname = str(b["name"])
                if bname in HELD_BACK_BLOCKS:
                    continue
                self.blocks[bname] = b
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                try:
                    raw_dict = base64.b64decode(c["dictionary"])
                except Exception as exc:
                    raise PbxError(f"Corrupt counts dictionary base64: {exc}") from exc
                if (len(raw_dict) % 4) != 0:
                    raise PbxError("Corrupt counts dictionary byte length")
                d = np.frombuffer(raw_dict, "<f4")
                if d.size > 256:
                    raise PbxError(f"Counts dictionary size {d.size} exceeds maximum 256")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0:
            raise PbxError(f"Negative block fetch bounds offset={offset}, size={size}")
        if offset + size > self.file_length:
            raise PbxError(f"Block [{offset}:{offset + size}] exceeds header file_length {self.file_length}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        if name not in self.blocks:
            raise PbxError(f"Missing required PBX block {name!r}")
        b = self.blocks[name]
        try:
            packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
            expected_crc = int(b["crc"])
            codec = int(b["codec"])
            raw_size = int(b["raw"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PbxError(f"Malformed block metadata for {name!r}: {exc}") from exc
        if (zlib.crc32(packed) & 0xFFFFFFFF) != expected_crc:
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, codec, raw_size)
        arrays = b.get("arrays")
        if not isinstance(arrays, list):
            raise PbxError(f"Malformed arrays list in block {name!r}")
        return {a["name"]: _decode_array(raw, a) for a in arrays}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    def cell_column(self, name: str) -> Any:
        key = name if name.startswith("cell/") else f"cell/{name}"
        if key not in self.blocks:
            raise KeyError(f"No cell column {name!r} in {self.path}")
        b = self.blocks[key]
        arr = next(iter(self._read_block(key).values()))
        if "categories" in b:
            return _decode_categorical(arr, b["categories"], as_pandas=False)
        return arr

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row_start, row_end, indptr, indices, data)` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts = _validate_starts(t.get("start"), self.n_cells, "counts.cells")
        n_sh = len(starts) - 1
        for k in ("offset", "size", "crc", "raw", "values"):
            if not isinstance(t.get(k), list) or len(t[k]) != n_sh:
                raise PbxError(f"Malformed counts.cells[{k!r}] table")
        try:
            width = int(t["index_width"])
            codec = int(t["codec"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PbxError(f"Malformed counts.cells metadata: {exc}") from exc
        for i in range(n_sh):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut, self.n_genes)
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx, vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full `(n_cells, n_genes)` float32 `scipy.sparse.csr_matrix`."""
        from scipy import sparse

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        if t_cells is not None:
            try:
                _cell_codec = int(t_cells["codec"])
            except (KeyError, TypeError, ValueError) as exc:
                raise PbxError(f"Malformed counts.cells codec: {exc}") from exc
        else:
            _cell_codec = -1
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (_cell_codec != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            starts = _validate_starts(t_cells.get("start"), self.n_cells, "counts.cells")
            vals_list = t_cells.get("values")
            if not isinstance(vals_list, list) or len(vals_list) != len(starts) - 1:
                raise PbxError("Malformed counts.cells['values'] table")
            total_nnz = int(sum(int(v) for v in vals_list))
            if total_nnz < 0:
                raise PbxError(f"Negative cell-chunk nnz sum {total_nnz}")
            indptr = np.zeros(self.n_cells + 1, dtype=np.int64)
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                if nnz:
                    indices[pos : pos + nnz] = sub_idx
                    data[pos : pos + nnz] = sub_val
                pos += nnz
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib fallback via deflate-raw gene shards (zero external dependencies)
        t_genes = c.get("genes")
        if t_genes is None:
            raise PbxError("No counts.genes fallback block in .pbx file and zstandard is unavailable")
        starts = _validate_starts(t_genes.get("start"), self.n_genes, "counts.genes")
        n_sh = len(starts) - 1
        for k in ("offset", "size", "crc", "raw", "values"):
            if not isinstance(t_genes.get(k), list) or len(t_genes[k]) != n_sh:
                raise PbxError(f"Malformed counts.genes[{k!r}] table")
        try:
            width = int(t_genes["index_width"])
            codec = int(t_genes["codec"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PbxError(f"Malformed counts.genes metadata: {exc}") from exc
        total_nnz = int(sum(int(v) for v in t_genes["values"]))
        if total_nnz < 0:
            raise PbxError(f"Negative gene-shard nnz sum {total_nnz}")
        g_indptr = np.zeros(self.n_genes + 1, dtype=np.int64)
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(n_sh):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut, self.n_cells)
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            if nnz:
                g_indices[pos : pos + nnz] = idx
                g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_dict(self, *, load_counts: bool = True) -> dict[str, Any]:
        """Return `{X, barcodes, obs, var, obsm, uns, shape}` with zero AnnData/pandas dependency."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = _decode_categorical(arr, b["categories"], as_pandas=False)
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            var["svg_category"] = (
                _decode_categorical(svg["category"], cats, as_pandas=False) if cats else svg["category"]
            )
        return {
            "X": self.read_counts_csr() if load_counts else None,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (self.n_cells, self.n_genes),
        }

    def to_anndata(self, *, load_counts: bool = True):
        """Materialize as an `anndata.AnnData`."""
        import anndata as ad
        import pandas as pd

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = _decode_categorical(arr, b["categories"], as_pandas=True)
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr() if load_counts else None
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame({"gene_name": self.gene_names()}, index=pd.Index(self.gene_ids(), name="gene_id")),
            obsm=obsm,
        )
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            cats = b_svg.get("categories")
            a.var["svg_category"] = (
                _decode_categorical(svg["category"], cats, as_pandas=True)
                if cats
                else pd.Categorical(svg["category"])
            )
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a


def read_pbx(source: str | os.PathLike[str], *, as_anndata: bool = False, load_counts: bool = True) -> Any:
    """Open a `.pbx` file or URL and return an `AnnData` (if `as_anndata=True`) or plain dict."""
    with PbxReader(source) as r:
        return r.to_anndata(load_counts=load_counts) if as_anndata else r.to_dict(load_counts=load_counts)


def open_pbx(source: str | os.PathLike[str] | PbxReader) -> PbxReader:
    """Open a `.pbx` file or HTTP(S) Range URL cleanly using the zero-dependency reader."""
    if isinstance(source, PbxReader):
        return source
    return PbxReader(source)
