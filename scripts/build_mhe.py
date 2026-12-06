#!/usr/bin/env python3
"""Build the threshold-CKKS programs in mhe/ (Go, Lattigo): mhe, pairmask and cancel.

    python scripts/build_mhe.py
    python scripts/build_mhe.py --no-download

Uses Go from PATH or from .tools/go. Without Go, the official release for this
platform is downloaded from go.dev into .tools/ (checksum verified); nothing is
installed system-wide.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, ".tools")


def find_go():
    local = os.path.join(TOOLS, "go", "bin", "go.exe" if os.name == "nt" else "go")
    if os.path.isfile(local):
        return local
    return shutil.which("go")


def download_go():
    sysname = {"Windows": "windows", "Linux": "linux", "Darwin": "darwin"}[platform.system()]
    arch = {"AMD64": "amd64", "x86_64": "amd64", "arm64": "arm64", "aarch64": "arm64"}[platform.machine()]
    ext = "zip" if sysname == "windows" else "tar.gz"
    rel = json.load(urllib.request.urlopen("https://go.dev/dl/?mode=json", timeout=60))[0]
    f = next(x for x in rel["files"] if x["os"] == sysname and x["arch"] == arch
             and x["filename"].endswith(ext))
    os.makedirs(TOOLS, exist_ok=True)
    path = os.path.join(TOOLS, f["filename"])
    print(f"downloading {f['filename']} ({f['size'] // 2 ** 20} MB) from go.dev ...")
    urllib.request.urlretrieve("https://go.dev/dl/" + f["filename"], path)
    with open(path, "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != f["sha256"]:
            os.remove(path)
            raise SystemExit("checksum of the Go archive does not match")
    if ext == "zip":
        with zipfile.ZipFile(path) as z:
            z.extractall(TOOLS)
    else:
        with tarfile.open(path) as t:
            t.extractall(TOOLS)
    os.remove(path)
    return find_go()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    go = find_go()
    if not go:
        if a.no_download:
            raise SystemExit("Go not found: install it (https://go.dev/dl) or run without --no-download")
        go = download_go()
    env = dict(os.environ)
    if go.startswith(TOOLS):
        env.update(GOPATH=os.path.join(TOOLS, "gopath"), GOCACHE=os.path.join(TOOLS, "gocache"))
    print(subprocess.run([go, "version"], capture_output=True, text=True).stdout.strip())
    ext = ".exe" if os.name == "nt" else ""
    # mhe itself; pairmask (pairwise one-time masks that clinic_tool adds to every update); cancel (the
    # ciphertext-cancellation attack, used only by the tests and experiments of the defence)
    for pkg, out in ((".", os.path.join(ROOT, "mhe", "mhe" + ext)),
                     ("./pairmask", os.path.join(ROOT, "mhe", "mhe_pairmask" + ext)),
                     ("./cancel", os.path.join(ROOT, "mhe", "mhe_cancel" + ext))):
        r = subprocess.run([go, "build", "-o", out, pkg], cwd=os.path.join(ROOT, "mhe"), env=env)
        if r.returncode != 0:
            raise SystemExit(f"building {pkg} failed")
        print(f"built: {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
