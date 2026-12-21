"""Build a PEP 427 cp310-abi3 wheel for slopmachine-pixelator (Windows or Linux)."""

from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import zipfile

DIST_NAME = "slopmachine-pixelator"
NORM_NAME = "slopmachine_pixelator"
VERSION = "0.1.1"
PY_TAG = "cp310"
ABI_TAG = "abi3"


def sha256_b64(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def build_wheel(
    native_lib: Path,
    plat_tag: str,
    out_dir: Path,
    python_src: Path,
    version: str = VERSION,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"{NORM_NAME}-{version}-{PY_TAG}-{ABI_TAG}-{plat_tag}.whl"
    wheel_path = out_dir / wheel_name
    dist_info = f"{NORM_NAME}-{version}.dist-info"

    is_win = "win" in plat_tag
    native_arcname = (
        "slopmachine/pixelator/_native.pyd"
        if is_win
        else "slopmachine/pixelator/_native.abi3.so"
    )

    records: list[tuple[str, str, str]] = []

    def add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
        zf.writestr(arcname, data, compress_type=zipfile.ZIP_DEFLATED)
        records.append((arcname, f"sha256={sha256_b64(data)}", str(len(data))))

    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {DIST_NAME}\n"
        f"Version: {version}\n"
        "Summary: Information-adaptive pixel art engine (Rust + Rayon CPU + wgpu GPU)\n"
        "Requires-Python: >=3.10\n"
        "Provides-Extra: pillow\n"
        'Requires-Dist: pillow>=10.0.0; extra == "pillow"\n'
    ).encode("utf-8")

    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: slopmachine-pixelator-build\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {PY_TAG}-{ABI_TAG}-{plat_tag}\n"
    ).encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w") as zf:
        for file_path in sorted(python_src.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(python_src).as_posix()
                add_bytes(zf, rel, file_path.read_bytes())

        add_bytes(zf, native_arcname, native_lib.read_bytes())
        add_bytes(zf, f"{dist_info}/METADATA", metadata)
        add_bytes(zf, f"{dist_info}/WHEEL", wheel_meta)

        record_arcname = f"{dist_info}/RECORD"
        lines = [f"{a},{h},{s}" for a, h, s in records]
        lines.append(f"{record_arcname},,")
        zf.writestr(
            record_arcname,
            ("\n".join(lines) + "\n").encode("utf-8"),
            compress_type=zipfile.ZIP_DEFLATED,
        )

    return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--plat", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    parser.add_argument(
        "--python-src",
        type=Path,
        default=Path("crates/pixelator-py/python"),
    )
    parser.add_argument("--version", type=str, default=VERSION)
    args = parser.parse_args()
    whl = build_wheel(args.native, args.plat, args.out_dir, args.python_src, args.version)
    print(whl)


if __name__ == "__main__":
    main()
