#!/usr/bin/env python3
"""Build the browser clinic (apps/web_clinic): everything goes to apps/web_clinic/build/ (not in git).

    python scripts/build_web.py [--no-download] [--skip-onnx]

1. mhe, pairmask and pq compiled to WebAssembly (GOOS=js GOARCH=wasm) from the unchanged sources in mhe/,
   plus Go's wasm_exec.js;
2. ONNX Runtime Web 1.22.0 (wasm build) from jsDelivr, checked against pinned SHA-256;
3. the frozen backbone of profile v2 (timm vit_small_patch16_224, num_classes=0) exported to ONNX and checked
   against PyTorch (needs the packages onnx, onnxscript and onnxruntime).
Prints the SHA-256 of every file of the build.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mhe as B  # noqa: E402

OUT = os.path.join(B.ROOT, "apps", "web_clinic", "build")
ORT_VERSION = "1.22.0"
ORT_FILES = {
    "ort.wasm.min.js": "65e09376df69107e881b5c34d2d37aed333a366b6d941073ec518168e269b87d",
    "ort-wasm-simd-threaded.wasm": "71aef04959c5c1b6de461b6538e2058e306610034a85aad2742d0c7fd4533fe4",
    "ort-wasm-simd-threaded.mjs": "30dd851d9c00622940500f71ddd2ff8820c5cb65270816080175b958705385a8",
}
ONNX_NAME = "vit_small_patch16_224.onnx"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_wasm(go):
    env = dict(os.environ, GOOS="js", GOARCH="wasm")
    if go.startswith(B.TOOLS):
        env.update(GOPATH=os.path.join(B.TOOLS, "gopath"), GOCACHE=os.path.join(B.TOOLS, "gocache"))
    for pkg, name in ((".", "mhe.wasm"), ("./pairmask", "pairmask.wasm"), ("./pq", "pq.wasm")):
        r = subprocess.run([go, "build", "-trimpath", "-ldflags=-s -w", "-o", os.path.join(OUT, name), pkg],
                           cwd=os.path.join(B.ROOT, "mhe"), env=env)
        if r.returncode != 0:
            raise SystemExit(f"building {pkg} for wasm failed")
    goroot = subprocess.run([go, "env", "GOROOT"], capture_output=True, text=True, env=env).stdout.strip()
    for sub in ("lib", "misc"):
        cand = os.path.join(goroot, sub, "wasm", "wasm_exec.js")
        if os.path.isfile(cand):
            shutil.copy(cand, os.path.join(OUT, "wasm_exec.js"))
            return
    raise SystemExit("wasm_exec.js not found in GOROOT")


def fetch_ort(no_download):
    for name, want in ORT_FILES.items():
        path = os.path.join(OUT, name)
        if not (os.path.isfile(path) and sha256(path) == want):
            if no_download:
                raise SystemExit(f"{name} missing; run without --no-download")
            url = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/{name}"
            print("downloading", url)
            urllib.request.urlretrieve(url, path)
        if sha256(path) != want:
            os.remove(path)
            raise SystemExit(f"checksum of {name} does not match the pinned value")


def export_onnx():
    import numpy as np
    import onnx
    import onnxruntime as ort
    import timm
    import torch
    sys.path.insert(0, B.ROOT)
    path = os.path.join(OUT, ONNX_NAME)
    m = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0).eval()
    torch.onnx.export(m, (torch.randn(1, 3, 224, 224),), path, dynamo=True, input_names=["x"], output_names=["f"],
                      dynamic_shapes={"x": {0: torch.export.Dim("b", min=1, max=64)}}, opset_version=17)
    onnx.save(onnx.load(path, load_external_data=True), path, save_as_external_data=False)
    if os.path.exists(path + ".data"):
        os.remove(path + ".data")
    x = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = m(x).numpy()
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})[0]
    err = float(np.abs(ref - got).max())
    print(f"ONNX vs PyTorch: max abs diff {err:.2e}")
    if err > 1e-3:
        raise SystemExit("the exported model does not match PyTorch")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--skip-onnx", action="store_true", help="keep an existing ONNX file")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    go = B.find_go()
    if not go:
        if a.no_download:
            raise SystemExit("Go not found: install it (https://go.dev/dl) or run without --no-download")
        go = B.download_go()
    build_wasm(go)
    fetch_ort(a.no_download)
    if not (a.skip_onnx and os.path.isfile(os.path.join(OUT, ONNX_NAME))):
        export_onnx()
    total = 0
    for name in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, name)
        total += os.path.getsize(p)
        print(f"{sha256(p)}  {os.path.getsize(p) / 1e6:8.2f} MB  {name}")
    print(f"total {total / 1e6:.1f} MB in {os.path.relpath(OUT, B.ROOT)}")


if __name__ == "__main__":
    main()
