import os
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.dist import Distribution


class _BinaryDist(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class _BuildPyWithNative(_build_py):
    def run(self) -> None:
        super().run()
        if os.environ.get("INTAGLIO_BUNDLE_NATIVE") == "1":
            src_dir = Path("src/intaglio")
            dst_dir = Path(self.build_lib) / "intaglio"
            dst_dir.mkdir(parents=True, exist_ok=True)
            strip_exe = shutil.which("strip")
            for fname in ("libintaglio_core.so", "libintaglio_core.dylib"):
                f = src_dir / fname
                if f.exists():
                    dst = dst_dir / fname
                    shutil.copy2(f, dst)
                    if strip_exe:
                        flag = "-x" if sys.platform == "darwin" else "--strip-unneeded"
                        subprocess.run([strip_exe, flag, str(dst)], check=False)
            if sys.platform == "darwin":
                for cuda_f in ("intaglio_cuda.fatbin.gz", "intaglio_cuda.cu"):
                    p = dst_dir / "csrc" / cuda_f
                    if p.exists():
                        p.unlink()


kwargs = {"cmdclass": {"build_py": _BuildPyWithNative}}
if os.environ.get("INTAGLIO_BUNDLE_NATIVE") == "1":
    kwargs["distclass"] = _BinaryDist

setup(**kwargs)
