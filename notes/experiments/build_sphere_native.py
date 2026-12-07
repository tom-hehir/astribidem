"""Reproduce the local native experiment in an isolated source/build directory."""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import pybind11


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--openssl-root", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    sources = json.loads((here / "sphere-backends-sources.json").read_text())
    for name, source in sources.items():
        archive = root / (name + ".tar.gz")
        if not archive.exists():
            urllib.request.urlretrieve(source["url"], archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != source["sha256"]:
            raise RuntimeError(f"{name}: source archive hash mismatch")
        if not (root / source["folder"]).exists():
            with tarfile.open(archive) as f:
                f.extractall(root, filter="data")
    command = [
        str(Path(sys.executable).parent / "cmake"),
        "-S",
        str(here / "sphere-native"),
        "-B",
        str(root / "build"),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSPHERE_SOURCES=" + str(root),
        "-Dpybind11_DIR=" + pybind11.get_cmake_dir(),
        "-DPYTHON_EXECUTABLE=" + sys.executable,
    ]
    if args.openssl_root:
        command += ["-DOPENSSL_ROOT_DIR=" + str(args.openssl_root)]
    subprocess.run(command, check=True)
    subprocess.run([command[0], "--build", str(root / "build"), "-j4"], check=True)


if __name__ == "__main__":
    main()
