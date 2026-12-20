#!/usr/bin/env python3
"""Build the helpers that are not part of build_mhe.py / build_pq.py:

  mhe/msolve -> mhe/mhe_msolve(.exe)   ring degree 2^14 and verifiable deterministic encryption for the masked
                                       solve of apps/clinic_masked.py
  mhe/sig    -> mhe/mhe_sig(.exe)      ML-DSA-65 signatures next to Ed25519 (hybrid signatures, clinic_tool --pqsig)

    python scripts/build_helpers.py [--no-download]

Separate from build_mhe.py and build_pq.py, whose sources are fixed by the hashes of earlier protocols. Uses the
same Go (PATH or .tools/go).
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
    for name in ("msolve", "sig", "forge"):
        out = os.path.join(B.ROOT, "mhe", f"mhe_{name}" + (".exe" if os.name == "nt" else ""))
        r = subprocess.run([go, "build", "-o", out, f"./{name}"], cwd=os.path.join(B.ROOT, "mhe"), env=env)
        if r.returncode != 0:
            raise SystemExit(f"building ./{name} failed")
        print(f"built: {os.path.relpath(out, B.ROOT)}")


if __name__ == "__main__":
    main()
