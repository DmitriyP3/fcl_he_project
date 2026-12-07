"""Compare every sha256 recorded in the protocols with the current files.

Reads results/deep_prompts/*.sha256 (sha256sum format) and the code/file hashes inside *protocol*.json and
*amendment*.json (string values of 64 hex digits whose key is a path). A file matches if the recorded hash equals the
sha256 of its bytes or of its bytes with CRLF turned into LF. Hashes of the protocol files themselves are reported
separately (those files must never change). Built browser files (web_clinic) are looked up in apps/web_clinic/build.

  python scripts/check_protocol_hashes.py          # summary and the list of files that no longer match
"""
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "deep_prompts")
HEX = re.compile(r"[0-9a-f]{64}")


def digests(path):
    b = open(path, "rb").read()
    return {hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()}


def resolve(p):
    for c in (p, os.path.join("results", "deep_prompts", p), os.path.join("apps", "web_clinic", "build", p)):
        q = os.path.normpath(os.path.join(ROOT, c)) if not os.path.isabs(c) else c
        if os.path.exists(q):
            return os.path.relpath(q, ROOT).replace("\\", "/")
    q = os.path.normpath(os.path.join(RES, p))       # paths written relative to results/deep_prompts
    return os.path.relpath(q, ROOT).replace("\\", "/") if os.path.exists(q) else p


def collect():
    rec = {}                                          # (protocol, path) -> set of recorded hashes

    def walk(o, proto):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and HEX.fullmatch(v) and ("/" in k or "." in k):
                    rec.setdefault((proto, resolve(k)), set()).add(v)
                else:
                    walk(v, proto)
        elif isinstance(o, list):
            for v in o:
                walk(v, proto)

    for f in sorted(glob.glob(os.path.join(RES, "*.sha256"))):
        proto = os.path.basename(f)[:-len(".sha256")]
        for line in open(f, encoding="utf-8"):
            m = re.match(r"([0-9a-f]{64})\s+\*?(.+)", line.strip())
            if m:
                rec.setdefault((proto, resolve(m.group(2).strip())), set()).add(m.group(1))
    jsons = glob.glob(os.path.join(RES, "*protocol*.json")) + glob.glob(os.path.join(RES, "*amendment*.json"))
    for f in sorted(set(jsons)):
        walk(json.load(open(f, encoding="utf-8")), os.path.basename(f)[:-len(".json")])
    return rec


def main():
    rec = collect()
    own, other = {}, {}
    for (proto, path), hs in rec.items():
        (own if os.path.basename(path) == proto + ".json" else other)[(proto, path)] = hs
    bad_own = [k for k, hs in own.items() if not os.path.exists(os.path.join(ROOT, k[1]))
               or not hs & digests(os.path.join(ROOT, k[1]))]
    bad = []
    for (proto, path), hs in sorted(other.items()):
        full = os.path.join(ROOT, path)
        if not os.path.exists(full):
            bad.append((proto, path, "missing"))
        elif not hs & digests(full):
            bad.append((proto, path, "changed"))
    print(f"protocol files hashed: {len(own)}, changed: {len(bad_own)}")
    print(f"code and result files hashed in the protocols: {len(other)}, no longer matching: {len(bad)} "
          f"({len({p for _, p, _ in bad})} distinct files)")
    for proto, path, why in bad:
        print(f"  {proto}: {path} ({why})")
    for k in bad_own:
        print(f"  PROTOCOL FILE CHANGED: {k}")
    return 1 if bad_own else 0


if __name__ == "__main__":
    sys.exit(main())
