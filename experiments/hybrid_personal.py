"""Personal choice for the hybrid: each clinic weighs the federated hybrid against its own model.

POST HOC (after the review of 01.12 and the results of hybrid_privacy_full.json, where under DP at eps 8 the
hybrid fell below a clinic working alone). The rule is the one method 2 already uses (core.analytic, personal):
every clinic, after the last task, chooses w in BETAS = (0, 0.25, 0.5, 0.75, 1) on its own validation images
(the 20 % share of val_rows, never trained on and never released) and classifies with

    (1 - w) * log_softmax(own LDA on its own frozen features)  +  w * M,
    M = [log_softmax(LDA from the decrypted frozen sums) + 0.5 (log_softmax(head) + log_softmax(LDA prompted))] / 2

(M is the validation-free mixture of hybrid_privacy.py scaled to a total weight of one). w = 0 is working alone,
w = 1 the hybrid. Ties go to the larger w (the exchange), as in core.analytic. The choice uses only what the clinic
already holds (the released, DP-protected quantities and its own images), so it is post-processing: no privacy
cost and no new release.

Nothing is retrained: the per-image scores of the runs (--dump of hybrid_privacy.py) are reused, and only the own
LDA is computed again from the frozen features (as local_faa in hybrid_privacy.py; its FAA is checked against the
stored FAA_local_lda).

    python experiments/hybrid_personal.py --design full \\
        --dump results/deep_prompts/scores_hybrid_privacy_full \\
        --runs results/deep_prompts/hybrid_privacy_full.json --out results/deep_prompts/hybrid_personal_full.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.analytic import feature_map, lda_weights  # noqa: E402

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def log_softmax(S):
    S = S - S.max(1, keepdims=True)
    return S - np.log(np.exp(S).sum(1, keepdims=True))


def mixture(ldaf, head, ldap):
    """The validation-free mixture of hybrid_privacy.py, scaled to a total weight of one."""
    return (log_softmax(ldaf) + 0.5 * (log_softmax(head) + log_softmax(ldap))) / 2.0


def choose_w(val_own, val_mix, val_y, betas=BETAS):
    """w with the best accuracy on the clinic's own validation images; ties: the larger w."""
    best = None
    for w in sorted(betas, reverse=True):
        acc = float((((1 - w) * val_own + w * val_mix).argmax(1) == val_y).mean())
        if best is None or acc > best[0] + 1e-12:
            best = (acc, w)
    return best[1]


def faa(d, pred):
    ok = pred == d["test_y"]
    seg = d["test_clinic"].astype(int) * 100 + d["test_task"].astype(int)
    return float(np.mean([ok[seg == s].mean() for s in np.unique(seg)]))


def personal(d, own_test, own_val):
    """d: one dump; own_test / own_val: log_softmax of each clinic's own LDA on the dump's test / val images."""
    mt = mixture(d["test_ldaf"].astype(np.float64), d["test_head"].astype(np.float64),
                 d["test_ldap"].astype(np.float64))
    mv = mixture(d["val_ldaf"].astype(np.float64), d["val_head"].astype(np.float64),
                 d["val_ldap"].astype(np.float64))
    pred = np.zeros(len(d["test_y"]), dtype=int)
    ws = []
    for i in np.unique(d["test_clinic"]):
        vi, ti = d["val_clinic"] == i, d["test_clinic"] == i
        w = choose_w(own_val[vi], mv[vi], d["val_y"][vi].astype(int)) if vi.any() else 1.0
        ws.append(w)
        pred[ti] = ((1 - w) * own_test[ti] + w * mt[ti]).argmax(1)
    return faa(d, pred), ws, faa(d, mt.argmax(1)), faa(d, own_test.argmax(1))


def main():
    import deep_prompts
    import torch
    import hybrid_privacy  # noqa: F401  (registers the setups with more clinics, "<setup>_c10")
    from deep_prompts import SETUPS, cd_task, load_split
    from l2p_real import DEV, Backbone, _index_clients
    from prompt_privacy import holdout_split

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setups", nargs="+", default=["blood_n1000", "blood_n150_noniid", "path_n150_noniid"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[81, 82, 83])
    ap.add_argument("--eps", nargs="+", default=["none", "8"])
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--test-set", choices=["dev", "confirm"], default="confirm")
    ap.add_argument("--design", choices=["holdout", "full"], required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--runs", required=True, help="results JSON of hybrid_privacy.py (FAA_local_lda is checked)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    deep_prompts.TEST_SET = args.test_set
    runs = json.load(open(args.runs, encoding="utf-8"))
    bb = Backbone()
    data, val = {}, {}
    for f in sorted({SETUPS[s]["flag"] for s in args.setups}):
        Itr, ytr, Ite, yte, Iv, yv, _ = load_split(f)
        Itr_g, Ite_g, Iv_g = (torch.from_numpy(x).to(DEV) for x in (Itr, Ite, Iv))
        data[f] = (Itr_g, ytr, Ite_g, yte, bb.cls_features(Itr_g), bb.cls_features(Ite_g))
        val[f] = (Iv_g, yv, bb.cls_features(Iv_g))
    out = {}
    for s in args.setups:
        flag = SETUPS[s]["flag"]
        Qtr, Qte, Qv = data[flag][4], data[flag][5], val[flag][2]
        for seed in args.seeds:
            clients = _index_clients(SETUPS[s], seed, args.tasks, data, incremental="data")
            if args.design == "holdout":
                clients, _ = holdout_split(clients, args.tasks - 1, seed)
            for e in args.eps:
                d = dict(np.load(os.path.join(args.dump, f"{s}_eps_{e}_seed_{seed}.npz")))
                K = d["test_head"].shape[1]
                own_t = np.zeros((len(d["test_y"]), K))
                own_v = np.zeros((len(d["val_y"]), K))
                for i, (cd, _) in enumerate(clients):
                    rows, ys = [], []
                    for t in range(args.tasks):
                        r_, y_ = cd_task(cd, t)
                        rows.append(r_)
                        ys.append(y_)
                    F = feature_map(Qtr[torch.cat(rows)].double().cpu().numpy())
                    Y = np.eye(K)[torch.cat(ys).cpu().numpy()]
                    W, b = lda_weights(F.T @ F, F.T @ Y, Y.sum(0))
                    for src, own, rows_, cl_ in ((Qte, own_t, d["test_row"], d["test_clinic"]),
                                                 (Qv, own_v, d["val_row"], d["val_clinic"])):
                        m = cl_ == i
                        Q = feature_map(src[torch.from_numpy(rows_[m].astype(np.int64)).to(DEV)].double().cpu().numpy())
                        own[m] = log_softmax(Q @ W + b)
                f_p, ws, f_mix, f_own = personal(d, own_t, own_v)
                key = (f"{s}|hybrid_personal|eps={e}|seed={seed}|test={args.test_set}"
                       + ("" if args.design == "holdout" else f"|design={args.design}"))
                rk = key.replace("hybrid_personal", "hybrid_privacy")
                ref = runs[rk]
                out[key] = {"FAA_personal": f_p, "w": ws, "FAA_mixture": f_mix, "FAA_local_lda": f_own,
                            "check_local_lda": abs(f_own - ref["FAA_local_lda"]) < 1e-9,
                            "check_mixture": abs(f_mix - ref["FAA_mixture"]) < 1e-9}
                print(f"[hybrid personal] {key}: personal {f_p:.4f} (w {ws}) mixture {f_mix:.4f} alone {f_own:.4f} "
                      f"checks {out[key]['check_local_lda']} {out[key]['check_mixture']}", flush=True)
                with open(args.out, "w", encoding="utf-8") as fh:
                    json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
