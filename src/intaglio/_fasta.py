"""Unified FASTA accessor: uses pyfaidx for indexed uncompressed/BGZF FASTA with zero-dep .fa/.fa.gz fallback."""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, Iterator, Union


class _SeqSlice:
    def __init__(self, seq: str):
        self._seq = seq

    def __len__(self) -> int:
        return len(self._seq)

    def __getitem__(self, item):
        return self._seq[item]

    def __str__(self) -> str:
        return self._seq

    @property
    def seq(self) -> str:
        return self._seq


class _SimpleFasta:
    """Zero-dependency fallback FASTA reader supporting plain .fa and plain .fa.gz files."""

    def __init__(self, path: Union[str, Path], sequence_always_upper: bool = True):
        p = str(path)
        self.filename = p
        self._seqs: Dict[str, str] = {}
        opener = gzip.open if p.lower().endswith((".gz", ".bgz", ".bgzf")) else open
        cur_name: str | None = None
        chunks: list[str] = []
        with opener(p, "rt", encoding="ascii", errors="ignore") as fh:
            for line in fh:
                if not line:
                    continue
                if line[0] == ">":
                    if cur_name is not None:
                        s = "".join(chunks)
                        self._seqs[cur_name] = s.upper() if sequence_always_upper else s
                    cur_name = line[1:].strip().split()[0]
                    chunks = []
                elif cur_name is not None:
                    chunks.append(line.strip())
        if cur_name is not None:
            s = "".join(chunks)
            self._seqs[cur_name] = s.upper() if sequence_always_upper else s

    def __contains__(self, key: object) -> bool:
        return str(key) in self._seqs

    def __getitem__(self, key: str) -> _SeqSlice:
        return _SeqSlice(self._seqs[key])

    def keys(self):
        return self._seqs.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self._seqs)

    def __len__(self) -> int:
        return len(self._seqs)

    def close(self) -> None:
        pass

    def __enter__(self) -> "_SimpleFasta":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def open_fasta(path: Union[str, Path], *, sequence_always_upper: bool = True):
    """Open FASTA (.fa, .fa.gz, .bgz) via pyfaidx when possible, else zero-dependency fallback."""
    p = str(path)
    try:
        import pyfaidx
        return pyfaidx.Fasta(p, sequence_always_upper=sequence_always_upper)
    except Exception:
        # Handles missing pyfaidx, plain gzipped .fa.gz (which pyfaidx refuses without BioPython),
        # or read-only directories where .fai cannot be written alongside the FASTA.
        return _SimpleFasta(p, sequence_always_upper=sequence_always_upper)
