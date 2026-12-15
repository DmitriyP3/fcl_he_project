"""Membership of patients, not images, in a released Gram sum (results/deep_prompts/patient_membership_protocol.json).

Every membership AUC of the paper is per image. Images of one patient are correlated, so an image-level AUC may
over- or understate what the sum tells about a patient. The NLM malaria set (thin blood smears, 200 patients, about
60 cell images each; data/features_independent_v2.npz) carries a patient id per image. A cohort of P member
patients contributes half of each patient's images ("in") to the Gram sum G; the other half ("out") stays with
the attacker, who asks whether the patient took part. P non-member patients and the remaining (reference)
patients complete the draw; the reference patients play the attacker's public images.
Attacks: leverage s(x) = -x^T (G + lam I)^-1 x (leakage_law.py) and the calibrated leverage of gram_tracing.py,
s(x) / x^T B x, B from the reference patients. AUCs:
    image_std        in-images of members against images of non-member patients (what the paper measures);
    image_same       in-images against the out-images of the same member patients;
    out_image        out-images of member patients against images of non-member patients;
    patient          per patient the mean score of the images the attacker holds (out-images for members,
                     a random half for non-members), member patients against non-member patients.

    FCL_PROFILE=v2 python experiments/patient_membership.py --out results/deep_prompts/patient_membership.json
    python experiments/patient_membership.py --stats results/deep_prompts/patient_membership.json
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import gram_tracing as GT  # noqa: E402
import leakage_law as LL  # noqa: E402

from core.analytic import feature_map  # noqa: E402

SEEDS = list(range(1401, 1411))
PATIENTS = [5, 10, 20, 40, 80]
MAX_IMG = 500


def patient_ids():
    """Rebuild the patient of every malaria image exactly as scripts/prepare_independent.py drew them, and check
    the result against the stored feature file (split sizes, labels and patient sets)."""
    import prepare_independent as PI
    dirs, rx, _, lim = PI.PRESETS["malaria"]
    root = next(os.path.join(ROOT, "data", "independent", d) for d in dirs
                if os.path.isdir(os.path.join(ROOT, "data", "independent", d)))
    rng = np.random.default_rng(0)
    _, y, groups, _, _ = PI.collect(root, rx, lim, rng)
    tr, te = PI.split_by_group(y, groups, 0.2, rng)
    z = np.load(os.path.join(ROOT, "data", "features_independent_v2.npz"))
    assert tr.sum() == len(z["indep_malaria_ytr"]) and te.sum() == len(z["indep_malaria_yte"])
    assert np.array_equal(y[tr], z["indep_malaria_ytr"]) and np.array_equal(y[te], z["indep_malaria_yte"])
    assert set(groups[tr]) == set(z["indep_malaria_groups_train"])
    assert set(groups[te]) == set(z["indep_malaria_groups_test"])
    X = feature_map(np.concatenate([z["indep_malaria_Xtr"], z["indep_malaria_Xte"]]))
    g = np.concatenate([groups[tr], groups[te]])
    return X, g


def auc(a, b):
    return LL.auc(np.r_[a, b], np.r_[np.ones(len(a)), np.zeros(len(b))].astype(int))


def run(X, g, seed, P):
    rng = np.random.default_rng([seed, P])
    pats = rng.permutation(np.unique(g))
    mem, non, ref = pats[:P], pats[P:2 * P], pats[2 * P:]
    idx_in, idx_out, own = [], [], {}
    for p in mem:
        ii = rng.permutation(np.flatnonzero(g == p))
        h = len(ii) // 2
        idx_in.append(ii[:h])
        idx_out.append(ii[h:])
        own[p] = ii[h:]
    for p in non:
        ii = rng.permutation(np.flatnonzero(g == p))
        own[p] = ii[:len(ii) // 2]
    idx_in, idx_out = np.concatenate(idx_in), np.concatenate(idx_out)
    idx_non = np.flatnonzero(np.isin(g, non))
    public = X[np.isin(g, ref)]
    M = X[idx_in]
    G = M.T @ M
    ev, U = GT.spectrum(public)
    n = len(idx_in)
    pick = lambda v: v if len(v) <= MAX_IMG else rng.choice(v, MAX_IMG, replace=False)  # noqa: E731
    a_in, a_out, a_non = pick(idx_in), pick(idx_out), pick(idx_non)
    out = {"seed": seed, "patients": P, "n_images": int(n), "n_reference": int(len(public)), "lam": {}}
    for lam in LL.LAMS:
        A = np.linalg.inv(G + lam * np.eye(G.shape[0]))
        B = GT.calib_matrix(ev, U, n, lam)
        plain = -np.einsum("ij,jk,ik->i", X, A, X)
        cal = plain / np.einsum("ij,jk,ik->i", X, B, X)
        rec = {}
        for name, s in (("plain", plain), ("calibrated", cal)):
            rec[name] = {
                "image_std": auc(s[a_in], s[a_non]),
                "image_same": auc(s[a_in], s[a_out]),
                "out_image": auc(s[a_out], s[a_non]),
                "patient": auc(np.array([s[own[p]].mean() for p in mem]), np.array([s[own[p]].mean() for p in non]))}
        out["lam"][str(lam)] = rec
    return out


def stats(path, n_boot=5000):
    d = json.load(open(path))
    res = {"protocol": "results/deep_prompts/patient_membership_protocol.json", "runs_started": d["started"],
           "by_patients": {}}
    rng = np.random.default_rng(0)
    for P in PATIENTS:
        rows = [r for r in d["runs"] if r["patients"] == P]
        if not rows:
            continue
        cell = {"n_images_mean": float(np.mean([r["n_images"] for r in rows])), "seeds": len(rows)}
        for att in ("plain", "calibrated"):
            for m in ("image_std", "image_same", "out_image", "patient"):
                # the worst case over the protocol's lambda per seed (as in the paper), then mean over seeds;
                # also lambda = 1 alone
                for tag, f in (("", lambda r, m=m, att=att: max(r["lam"][lam][att][m] for lam in r["lam"])),
                               ("_lam1", lambda r, m=m, att=att: r["lam"]["1.0"][att][m])):
                    v = np.array([f(r) for r in rows])
                    b = [float(rng.choice(v, len(v)).mean()) for _ in range(n_boot)]
                    cell[f"{att}_{m}{tag}"] = {"mean": float(v.mean()), "ci95": [float(np.percentile(b, 2.5)),
                                                                                 float(np.percentile(b, 97.5))]}
            dv = np.array([max(r["lam"][lam][att]["image_std"] for lam in r["lam"])
                           - max(r["lam"][lam][att]["image_same"] for lam in r["lam"]) for r in rows])
            b = [float(rng.choice(dv, len(dv)).mean()) for _ in range(n_boot)]
            cell[f"{att}_std_minus_same"] = {"mean": float(dv.mean()), "ci95": [float(np.percentile(b, 2.5)),
                                                                               float(np.percentile(b, 97.5))]}
        res["by_patients"][P] = cell
    best = lambda m: max(res["by_patients"][P][f"{a}_{m}"]["ci95"][0] for P in res["by_patients"]  # noqa: E731
                         for a in ("plain", "calibrated"))
    res["verdict"] = {
        "Q1_patient_level_leaks": best("patient") > 0.55,
        "Q2_out_images_flagged": best("out_image") > 0.55,
        "Q3_image_auc_differs_by_non_member_choice": any(
            res["by_patients"][P][f"{a}_std_minus_same"]["ci95"][0] > 0
            or res["by_patients"][P][f"{a}_std_minus_same"]["ci95"][1] < 0
            for P in res["by_patients"] for a in ("plain", "calibrated")),
    }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--stats")
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--patients", nargs="*", type=int, default=PATIENTS)
    a = ap.parse_args()
    if a.stats:
        res = stats(a.stats)
        out = a.stats.replace(".json", "_stats.json")
        json.dump(res, open(out, "w"), indent=1)
        print(json.dumps(res["verdict"]), "->", out)
        for P, c in res["by_patients"].items():
            print(f"P={P} (n~{c['n_images_mean']:.0f}): " + "  ".join(
                f"{k} {c[k]['mean']:.3f}" for k in c if isinstance(c[k], dict)))
        return
    started = datetime.now().isoformat(timespec="seconds")
    X, g = patient_ids()
    print(f"malaria: {len(X)} images, {len(np.unique(g))} patients", flush=True)
    runs, t0 = [], time.time()
    for s in a.seeds:
        for P in a.patients:
            runs.append(run(X, g, s, P))
        print(f"seed {s} done ({time.time() - t0:.0f} s)", flush=True)
        json.dump({"started": started, "runs": runs}, open(a.out, "w"))


if __name__ == "__main__":
    main()
