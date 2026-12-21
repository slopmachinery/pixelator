"""Build a self-contained PEP 625 sdist (.tar.gz) for slopmachine-pixelator."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import tarfile

DIST_NAME = "slopmachine-pixelator"
NORM_NAME = "slopmachine_pixelator"
VERSION = "0.1.1"


def add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = 0
    tf.addfile(info, io.BytesIO(data))


def build_sdist(repo_root: Path, out_dir: Path, version: str = VERSION) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{NORM_NAME}-{version}"
    sdist_path = out_dir / f"{prefix}.tar.gz"

    pkg_info = (
        "Metadata-Version: 2.1\n"
        f"Name: {DIST_NAME}\n"
        f"Version: {version}\n"
        "Summary: Information-adaptive pixel art engine (Rust + Rayon CPU + wgpu GPU)\n"
        "Requires-Python: >=3.10\n"
        "Provides-Extra: pillow\n"
        'Requires-Dist: pillow>=10.0.0; extra == "pillow"\n'
    ).encode("utf-8")

    # Root pyproject.toml inside sdist pointing maturin at crates/pixelator-py
    pyproject_toml = (
        "[build-system]\n"
        'requires = ["maturin>=1.7,<2.0"]\n'
        'build-backend = "maturin"\n\n'
        "[project]\n"
        f'name = "{DIST_NAME}"\n'
        f'version = "{version}"\n'
        'description = "Information-adaptive pixel art engine (Rust + Rayon CPU + wgpu GPU)"\n'
        'requires-python = ">=3.10"\n\n'
        "[project.optional-dependencies]\n"
        'pillow = ["pillow>=10.0.0"]\n\n'
        "[tool.maturin]\n"
        'manifest-path = "crates/pixelator-py/Cargo.toml"\n'
        'python-source = "crates/pixelator-py/python"\n'
        'module-name = "slopmachine.pixelator._native"\n'
        'features = ["pyo3/extension-module", "pyo3/abi3-py310"]\n'
    ).encode("utf-8")

    # Minimal workspace Cargo.toml containing only the crates needed for pixelator-py
    cargo_toml = (
        "[workspace]\n"
        'resolver = "2"\n'
        "members = [\n"
        '    "crates/pixelator-core",\n'
        '    "crates/pixelator-py",\n'
        "]\n\n"
        "[workspace.package]\n"
        f'version = "{version}"\n'
        'edition = "2024"\n\n'
        "[profile.release]\n"
        "opt-level = 3\n"
        'lto = "thin"\n'
    ).encode("utf-8")

    include_dirs = [
        repo_root / "crates" / "pixelator-core",
        repo_root / "crates" / "pixelator-py",
    ]

    with tarfile.open(sdist_path, "w:gz") as tf:
        add_bytes(tf, f"{prefix}/PKG-INFO", pkg_info)
        add_bytes(tf, f"{prefix}/pyproject.toml", pyproject_toml)
        add_bytes(tf, f"{prefix}/Cargo.toml", cargo_toml)

        lock_path = repo_root / "Cargo.lock"
        if lock_path.is_file():
            add_bytes(tf, f"{prefix}/Cargo.lock", lock_path.read_bytes())

        for base_dir in include_dirs:
            for p in sorted(base_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(repo_root).as_posix()
                # Skip inner pyproject.toml (we provide the root one) and caches
                if rel == "crates/pixelator-py/pyproject.toml":
                    continue
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                    continue
                add_bytes(tf, f"{prefix}/{rel}", p.read_bytes())

    return sdist_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    parser.add_argument("--version", type=str, default=VERSION)
    args = parser.parse_args()
    sdist = build_sdist(args.repo_root.resolve(), args.out_dir, args.version)
    print(sdist)


if __name__ == "__main__":
    main()
