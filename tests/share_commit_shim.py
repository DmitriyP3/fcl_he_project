"""Test helper: the share-commitment steps of apps/clinic_tool.py for tests written as decshare -> apply.

In consortia with share_commit (init of this version) decshare writes a signed commitment instead of a share, and the
share is released by reveal once every clinic of the decrypting set has committed. with_commitments(tool) returns a
tool function that runs exactly those protocol steps:

    decshare ... --out X      ->  decshare ... --out X.commit.json      (X is remembered with the clinic's arguments)
    apply ... --shares X Y Z  ->  reveal at every clinic whose share X is not released yet, with the commitments
                                  X.commit.json, Y.commit.json, Z.commit.json; then apply ... --commits (the same)

run.release(shares) runs the reveal steps alone (for tests that read the released shares).
Consortia without share_commit are passed through unchanged.
"""
import json
import os


def _opt(args, name):
    """Values of option name in a clinic_tool argument list (up to the next --option)."""
    if name not in args:
        return None
    i = args.index(name) + 1
    out = []
    while i < len(args) and not str(args[i]).startswith("--"):
        out.append(args[i])
        i += 1
    return out


def with_commitments(tool):
    made = {}

    def commit_on(args):
        d = _opt(args, "--dir")
        try:
            return bool(json.load(open(os.path.join(str(d[0]), "consortium.json"), encoding="utf-8"))
                        .get("share_commit"))
        except (OSError, ValueError, TypeError):
            return False

    def run(*args):
        args = list(args)
        if args and args[0] == "decshare" and commit_on(args):
            i = args.index("--out") + 1
            out = str(args[i])
            args[i] = out + ".commit.json"
            res = tool(*args)
            made[out] = [a for j, a in enumerate(args) if j not in (i - 1, i)]
            return res
        if args and args[0] == "apply" and commit_on(args) and _opt(args, "--shares") and "--commits" not in args:
            have = release(_opt(args, "--shares"))
            return tool(*args, "--commits", *have)
        return tool(*args)

    def release(shares):
        """reveal at every clinic whose share is not released yet; returns the commitments of these shares."""
        shares = [str(s) for s in shares]
        have = [c for c in (s + ".commit.json" for s in shares) if os.path.exists(c)]
        for s in shares:
            if not os.path.exists(s) and s in made:
                tool("reveal", "--dir", *_opt(made[s], "--dir"), "--state", *_opt(made[s], "--state"),
                     "--updates", *_opt(made[s], "--updates"), "--commits", *have, "--out", s)
        return have

    run.release = release
    return run
