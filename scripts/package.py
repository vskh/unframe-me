"""Create a portable archive from a native PyInstaller build."""

import argparse
import hashlib
import platform
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    args = parser.parse_args()
    folder = args.dist / "UnframeMe"
    executable = folder / ("UnframeMe.exe" if platform.system() == "Windows" else "UnframeMe")
    if not executable.is_file():
        parser.error(f"Build with packaging/unframe-me.spec first: missing {executable}")
    system = platform.system().lower()
    architecture = platform.machine().lower()
    if architecture in ("amd64", "x86_64"):
        architecture = "x86_64"
    kind = "zip" if system == "windows" else "gztar"
    archive = Path(
        shutil.make_archive(
            str(args.dist / f"UnframeMe-{system}-{architecture}"),
            kind,
            root_dir=args.dist,
            base_dir=folder.name,
        )
    )
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_name(archive.name + ".sha256").write_text(
        f"{checksum}  {archive.name}\n", encoding="ascii"
    )
    print(archive)


if __name__ == "__main__":
    main()
