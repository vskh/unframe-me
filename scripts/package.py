"""Create a portable archive from a native PyInstaller build."""

import argparse
import hashlib
import platform
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    args = parser.parse_args()
    system = platform.system().lower()
    folder = args.dist / ("UnframeMe.app" if system == "darwin" else "UnframeMe")
    executable = (
        folder / "Contents" / "MacOS" / "UnframeMe"
        if system == "darwin"
        else folder / ("UnframeMe.exe" if system == "windows" else "UnframeMe")
    )
    if not executable.is_file():
        parser.error(f"Build with packaging/unframe-me.spec first: missing {executable}")
    architecture = platform.machine().lower()
    if architecture in ("arm64", "aarch64"):
        architecture = "arm64"
    elif architecture in ("amd64", "x86_64"):
        architecture = "x86_64"
    name = args.dist / f"UnframeMe-{system}-{architecture}"
    if system == "darwin":
        archive = name.with_suffix(".zip")
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(folder), str(archive)],
            check=True,
        )
    else:
        kind = "zip" if system == "windows" else "gztar"
        archive = Path(
            shutil.make_archive(str(name), kind, root_dir=args.dist, base_dir=folder.name)
        )
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_name(archive.name + ".sha256").write_text(
        f"{checksum}  {archive.name}\n", encoding="ascii"
    )
    print(archive)


if __name__ == "__main__":
    main()
