#!/usr/bin/env python3
"""Order cost: the same images of the same clinics, arriving one hospital (or CT plane) after another or mixed.

    python experiments/order_cost.py mixed [arguments of deep_prompts.py]
        runs deep_prompts.py with the images of every clinic shuffled over its tasks. Every clinic keeps its images,
        the number of images per task and the test images; only the order changes. The classifier from the
        one-shot sums is the same for both orders, because a sum does not depend on the order of its terms.
    python experiments/order_cost.py stats --shift DIR [DIR ...] --mixed DIR [DIR ...] --group NAME=setup,setup
        --seeds 1-10 --out FILE
        order cost = final accuracy after the mixed order minus final accuracy after the shifted order, for the
        network, for the fixed mixture with the sums, and the difference of the two.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
UNITS = {"prompts": "deep", "LoRA": "lora"}      # trained on the training images only; no validation image is used
PRIMARY = ("order_cost_network", "gain_shift", "mixture_minus_sums_shift")


def mix_tasks(clients, seed: int):
    """Training images of every clinic shuffled over its tasks; task sizes, labels and test images stay."""
    rng = np.random.default_rng(30_000 + seed)
    for cd, _ in clients:
        X = np.concatenate([t.X_train for t in cd.tasks])
        y = np.concatenate([t.y_train for t in cd.tasks])
        p = rng.permutation(len(y))
        cuts = np.cumsum([len(t.y_train) for t in cd.tasks])[:-1]
        for t, rows in zip(cd.tasks, np.split(p, cuts)):
            t.X_train, t.y_train = X[rows], y[rows]
    return clients


def run_mixed(argv):
    import deep_prompts as DP
    original = DP._view_clients
    DP._view_clients = lambda setup, seed, n_tasks, data, **kw: mix_tasks(original(setup, seed, n_tasks, data, **kw),
                                                                         seed)
    sys.argv = ["deep_prompts.py", *argv]
    DP.main()


def methods(d) -> dict:
    """Per-image correctness of the network, the sums alone and their fixed mixture."""
    import confirm_stats as CS
    y = d["test_y"]
    lt = {k: CS.H.log_softmax(d[f"test_{k}"].astype(np.float64)) for k in ("lda", "head", "ldap")}
    return {"network": d["test_head"].argmax(1) == y, "sums": lt["lda"].argmax(1) == y,
            "mixture": (lt["lda"] + 0.5 * (lt["head"] + lt["ldap"])).argmax(1) == y}


def load(folders, setups, seeds):
    import confirm_stats as CS
    out = {}
    for f in folders:
        for s, kinds in CS.load_runs(f, seeds, {t: "threshold" for t in UNITS.values()}).items():
            if s in setups:
                for tag, runs in kinds.items():
                    out.setdefault((s, tag), {}).update(runs)
    return out


def stats(args):
    import confirm_stats as CS
    seeds = CS.seeds_arg(args.seeds)
    name, _, setups = args.group.partition("=")
    setups = setups.split(",")
    sh, mi = load(args.shift, setups, seeds), load(args.mixed, setups, seeds)
    rng = np.random.default_rng(0)
    res = {"seeds": args.seeds, "n_boot": args.n_boot, "setups": setups, "units": {}}
    for unit, tag in UNITS.items():
        per, n_img = {}, {}
        for s in setups:
            a, b = sh.get((s, tag), {}), mi.get((s, tag), {})
            if sorted(a) != seeds or sorted(b) != seeds:
                raise SystemExit(f"{s} {tag}: runs missing (shift {sorted(a)}, mixed {sorted(b)})")
            rows = []
            for k in seeds:
                if not np.array_equal(a[k]["test_row"], b[k]["test_row"]):
                    raise SystemExit(f"{s} {tag} seed {k}: different test images")
                seg = np.unique(a[k]["test_clinic"].astype(int) * 100 + a[k]["test_task"], return_inverse=True)[1]
                old = a[k]["test_task"] < a[k]["test_task"].max()
                ma, mb = methods(a[k]), methods(b[k])
                same = float((ma["sums"] == mb["sums"]).mean())
                if same < 0.99:
                    raise SystemExit(f"{s} {tag} seed {k}: the sums differ between the orders ({same:.3f})")
                rows.append((ma, mb, seg, a[k]["test_row"].astype(int), old))
            per[s] = rows
            ds = s.split("_")[0]
            n_img[ds] = max(n_img.get(ds, 0), 1 + max(int(r[3].max()) for r in rows))

        def values(r, w):
            ma, mb, seg, row, old = r
            acc = {(o, m): CS.weighted_faa(x[m], seg, w[row]) for o, x in (("shift", ma), ("mixed", mb)) for m in x}
            part = {(p, m): CS.weighted_faa(ma[m][sel], seg[sel], w[row][sel])
                    for p, sel in (("old", old), ("newest", ~old)) for m in ma}
            cn, cm = (acc["mixed", m] - acc["shift", m] for m in ("network", "mixture"))
            g_old, g_new = (part[p, "mixture"] - part[p, "network"] for p in ("old", "newest"))
            return np.array([cn, cm, cn - cm, acc["shift", "mixture"] - acc["shift", "network"],
                             acc["mixed", "mixture"] - acc["mixed", "network"], g_old, g_new,
                             acc["shift", "mixture"] - acc["shift", "sums"],
                             acc["mixed", "mixture"] - acc["mixed", "sums"], acc["shift", "network"],
                             acc["shift", "sums"], acc["shift", "mixture"], acc["mixed", "network"],
                             acc["mixed", "mixture"]])
        labels = ["order_cost_network", "order_cost_mixture", "order_cost_saved", "gain_shift", "gain_mixed",
                  "gain_old_tasks", "gain_newest_task", "mixture_minus_sums_shift",
                  "mixture_minus_sums_mixed", "acc_shift_network", "acc_shift_sums", "acc_shift_mixture",
                  "acc_mixed_network", "acc_mixed_mixture"]
        point = {s: np.mean([values(r, np.ones(n_img[s.split("_")[0]])) for r in rows], 0) for s, rows in per.items()}
        boot = np.empty((args.n_boot, len(labels)))
        for b in range(args.n_boot):
            w = {k: rng.poisson(1.0, n).astype(np.float64) for k, n in sorted(n_img.items())}
            boot[b] = np.mean([np.mean([values(rows[i], w[s.split("_")[0]])
                                        for i in rng.integers(0, len(rows), len(rows))], 0)
                               for s, rows in per.items()], 0)
        mean = np.mean(list(point.values()), 0)
        res["units"][unit] = {
            "pooled": {k: {"pp": 100 * float(mean[j]), "ci95_pp": [100 * float(np.percentile(boot[:, j], q))
                                                                 for q in (2.5, 97.5)],
                           "p": float(min(1.0, 2 * min((boot[:, j] <= 0).mean(), (boot[:, j] >= 0).mean())))}
                       for j, k in enumerate(labels)},
            "per_setting": {s: {k: 100 * float(v[j]) for j, k in enumerate(labels)} for s, v in point.items()}}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({name: res}, f, indent=1)


def merge(args):
    import confirm_stats as CS
    res = {"protocol": "results/deep_prompts/order_cost_protocol.json", "runs_started": args.started,
           "stats_written": datetime.now().isoformat(timespec="seconds"), "groups": {}}
    for f in args.parts:
        res["groups"].update(json.load(open(f, encoding="utf-8")))
    ps = {f"{g}|{u}|{k}": v["pooled"][k]["p"] for g, r in res["groups"].items() for u, v in r["units"].items()
          for k in PRIMARY if k == "order_cost_network" or g not in args.seen_shift}
    adj = CS.holm(ps)
    res["primary"] = {}
    for key, p in adj.items():
        g, u, k = key.split("|")
        v = res["groups"][g]["units"][u]["pooled"][k]
        res["primary"][key] = {**v, "p_holm": p, "supported": bool(v["pp"] > 0 and p < 0.05)}
        print(f"{key:36s} {v['pp']:+.2f} pp [{v['ci95_pp'][0]:+.2f}; {v['ci95_pp'][1]:+.2f}], Holm {p:.4f}")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "mixed":
        return run_mixed(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--shift", nargs="+", required=True)
    s.add_argument("--mixed", nargs="+", required=True)
    s.add_argument("--group", required=True)
    s.add_argument("--seeds", required=True)
    s.add_argument("--n-boot", type=int, default=5000)
    s.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("parts", nargs="+")
    m.add_argument("--started", default="")
    m.add_argument("--seen-shift", nargs="*", default=[],
                   help="groups whose shifted runs were seen before the protocol: only their order cost is primary")
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    (stats if args.cmd == "stats" else merge)(args)


if __name__ == "__main__":
    main()
