#!/usr/bin/env python3
"""Build what the browser clinic app (apps/web_clinic/app.html) needs beyond scripts/build_web.py:

  mhe/sig -> apps/web_clinic/build/sig.wasm    ML-DSA-65 (hybrid signatures) compiled to WebAssembly from the same
                                                source as mhe/mhe_sig(.exe)

    python scripts/build_web.py          # mhe, pairmask, pq to WebAssembly, ONNX Runtime Web, the ViT-S in ONNX
    python scripts/build_web_app.py      # then this

Separate from build_web.py, whose source is fixed by the hash of an earlier protocol. Uses the same Go.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mhe as B  # noqa: E402
import build_web as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    if not os.path.isfile(os.path.join(W.OUT, "mhe.wasm")):
        raise SystemExit("run scripts/build_web.py first")
    go = B.find_go()
    if not go:
        if a.no_download:
            raise SystemExit("Go not found: install it (https://go.dev/dl) or run without --no-download")
        go = B.download_go()
    env = dict(os.environ, GOOS="js", GOARCH="wasm")
    if go.startswith(B.TOOLS):
        env.update(GOPATH=os.path.join(B.TOOLS, "gopath"), GOCACHE=os.path.join(B.TOOLS, "gocache"))
    out = os.path.join(W.OUT, "sig.wasm")
    r = subprocess.run([go, "build", "-trimpath", "-ldflags=-s -w", "-o", out, "./sig"],
                       cwd=os.path.join(B.ROOT, "mhe"), env=env)
    if r.returncode != 0:
        raise SystemExit("building ./sig for wasm failed")
    print(f"{W.sha256(out)}  {os.path.getsize(out) / 1e6:8.2f} MB  sig.wasm")


if __name__ == "__main__":
    main()
