#!/usr/bin/env python3
"""Build mhe/pq (hybrid X25519 + ML-KEM-768 sealing and a second layer of pairwise masks) as mhe/mhe_pq(.exe).

    python scripts/build_pq.py [--no-download]

Separate from build_mhe.py, whose source is fixed by the hashes of earlier protocols. Uses the same Go
(PATH or .tools/go); crypto/mlkem needs Go 1.24 or later.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mhe as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    go = B.find_go()
    if not go:
        if a.no_download:
            raise SystemExit("Go not found: install it (https://go.dev/dl) or run without --no-download")
        go = B.download_go()
    env = dict(os.environ)
    if go.startswith(B.TOOLS):
        env.update(GOPATH=os.path.join(B.TOOLS, "gopath"), GOCACHE=os.path.join(B.TOOLS, "gocache"))
    out = os.path.join(B.ROOT, "mhe", "mhe_pq" + (".exe" if os.name == "nt" else ""))
    r = subprocess.run([go, "build", "-o", out, "./pq"], cwd=os.path.join(B.ROOT, "mhe"), env=env)
    if r.returncode != 0:
        raise SystemExit("building ./pq failed")
    print(f"built: {os.path.relpath(out, B.ROOT)}")


if __name__ == "__main__":
    main()
