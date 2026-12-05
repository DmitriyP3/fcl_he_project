"""Post hoc check (written during the review of the IEEE version, 2 December 2026; not part of any protocol).

Reruns experiments/confirm_means_dp.py for one dataset / one federation at one budget with the same random streams,
captures what the last clinic receives, and reports (1) the per-run AUC of the pre-specified attack, which must equal
the stored value, (2) a global and a class-stratified permutation test, (3) a Gaussian likelihood-ratio attack, and
(4) an oracle that knows every other member exactly. The oracle ranks the whole candidate pool against one shared
noise draw, so its AUC is not bounded by the single-candidate value Phi(1/(sqrt(2) sigma_C)) ("oracle_theory").

Usage (from the project root): python experiments/posthoc_dp_means_oracle.py OUT_DIR [dataset regime eps]"""
import json
import os
import sys

import numpy as np

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, ROOT)
import confirm_means_dp as CMD  # noqa: E402
import means_privacy as M  # noqa: E402

OUT = sys.argv[1]
DS = sys.argv[2] if len(sys.argv) > 2 else "organ"
REG = sys.argv[3] if len(sys.argv) > 3 else "n150_noniid_c50"
EPS = sys.argv[4] if len(sys.argv) > 4 else "1"
CAP = []
cur = {}

_orig_eval, _orig_centre, _orig_trace = CMD.eval_space, CMD.centre, M.tracing_scores


def centre(Q, m):
    r = _orig_centre(Q, m)
    cur["Qe"] = r
    return r


def trace(Fc, yc, mu_L, n_L, m_R, n_R, S=None):
    cur.setdefault("calls", []).append(dict(Fc=Fc, yc=yc, mu_L=mu_L, n_L=n_L, m_R=m_R, n_R=n_R, S=S))
    return _orig_trace(Fc, yc, mu_L, n_L, m_R, n_R, S)


def eval_space(Q, task_rows, own_rows, tests, vr, yv, Fc_idx, K, n, tasks, epses, seed, n_perm, HP, space="d384"):
    cur.clear()
    res = _orig_eval(Q, task_rows, own_rows, tests, vr, yv, Fc_idx, K, n, tasks, epses, seed, n_perm, HP, space)
    CAP.append(dict(seed=seed, n=n, K=K, tasks=tasks, task_rows=task_rows, own_rows=own_rows, Fc_idx=Fc_idx,
                    Qe=cur["Qe"], calls=list(cur["calls"]), att=res[2]))
    return res


CMD.eval_space, CMD.centre, M.tracing_scores = eval_space, centre, trace


def auc(s, lab):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = lab.sum()
    n0 = len(lab) - n1
    return (r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def strat_perm_p(s, lab, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    obs = auc(s, lab)
    cnt = 0
    for _ in range(B):
        p = lab.copy()
        for k in np.unique(y):
            ix = np.where(y == k)[0]
            p[ix] = rng.permutation(p[ix])
        cnt += auc(s, p) >= obs - 1e-12
    return (1 + cnt) / (B + 1)


def glob_perm_p(s, lab, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    obs = auc(s, lab)
    return (1 + sum(auc(s, rng.permutation(lab)) >= obs - 1e-12 for _ in range(B))) / (B + 1)


if __name__ == "__main__":
    sys.argv = ["confirm_means_dp.py", "--test", "fresh6", "--datasets", DS, "--regimes", REG, "--spaces", "c384",
                "--eps", EPS, "--out", os.path.join(OUT, f"rerun_{DS}_{REG}.json")]
    CMD.main()
    eps = float(EPS)
    z = CMD.noise_for_epsilon(1.0, 1, CMD.DELTA, eps)
    s_c, s_n, s_m, _ = CMD.budget(z, "c384")
    print("z", z, "sigma_C", s_c, "sigma_n", s_n, "sigma_m", s_m)
    rows = []
    for c in CAP:
        n, K, tasks = c["n"], c["K"], c["tasks"]
        Fm_idx, non_idx, ym, ynon = c["Fc_idx"]
        lab = np.r_[np.ones(len(Fm_idx)), np.zeros(len(non_idx))].astype(int)
        # calls: eps None -> 3 calls, eps -> 3 calls (w0.5, w0.1, plain)
        cl = c["calls"][3]
        Fc, yc, mu_L, n_L, m_R, n_R = (cl[k] for k in ("Fc", "yc", "mu_L", "n_L", "m_R", "n_R"))
        s_prim = _orig_trace(Fc, yc, mu_L, n_L, m_R, n_R, cl["S"])
        s_plain = _orig_trace(Fc, yc, mu_L, n_L, m_R, n_R, None)
        Qtr = c["Qe"][0]
        # released sums of the others' last task (noisy) and their true value
        C_L = mu_L * n_L[None, :]
        C_true = np.zeros_like(C_L)
        for j in range(n - 1):
            r, y = c["task_rows"][j][-1]
            C_true += Qtr[r].T @ np.eye(K)[y]
        eta = C_L - C_true
        # reference: the others' earlier tasks plus the attacker's own exact data (all tasks), per class
        r_o, y_o = c["own_rows"][n - 1]
        C_o, N_o = Qtr[r_o].T @ np.eye(K)[y_o], np.eye(K)[y_o].sum(0)
        C_R = m_R * n_R[None, :]
        m_ref = (C_R + C_o) / np.maximum(n_R + N_o, 1.0)[None, :]
        # Gaussian likelihood-ratio score: residual of the released sum against N_L * reference
        R = C_L - n_L[None, :] * m_ref
        a = Fc - m_ref[:, yc].T
        v = np.mean([np.sum((Qtr[r_o][y_o == k] - m_ref[:, k]) ** 2, 1).mean() for k in np.unique(y_o)
                     if (y_o == k).sum() > 1]) / Fc.shape[1]
        tau2 = s_c ** 2 + n_L[yc] * v
        s_lr = (np.einsum("ij,ij->i", a, R[:, yc].T) - 0.5 * np.einsum("ij,ij->i", a, a)) / tau2
        # same but without the -1/2 |a|^2 term (pure correlation, unnormalised)
        s_corr = np.einsum("ij,ij->i", a, R[:, yc].T) / np.sqrt(tau2)
        # oracle: all other members known -> residual = eta (+ x for a member)
        is_mem = lab == 1
        Rm = eta[:, yc].T + np.where(is_mem[:, None], Fc, 0.0)
        s_or = np.einsum("ij,ij->i", Fc, Rm)
        ystr = yc
        np.savez_compressed(os.path.join(OUT, f"cap_{DS}_{REG}_e{EPS}_s{c['seed']}.npz"), Fc=Fc, yc=yc, lab=lab,
                            C_L=C_L, n_L=n_L, C_R=C_R, n_R=n_R, C_o=C_o, N_o=N_o, Fo=Qtr[r_o], yo=y_o, eta=eta,
                            S=cl["S"], s_c=s_c)
        row = dict(seed=c["seed"], members=int(lab.sum()),
                   auc_primary=auc(s_prim, lab), auc_primary_json=c["att"][f"{eps:g}"]["auc_w0.5"],
                   p_json=c["att"][f"{eps:g}"]["p_primary"],
                   p_global=glob_perm_p(s_prim, lab, seed=c["seed"]),
                   p_strat=strat_perm_p(s_prim, lab, ystr, seed=c["seed"]),
                   auc_plain=auc(s_plain, lab), auc_lr=auc(s_lr, lab), auc_corr=auc(s_corr, lab),
                   p_strat_lr=strat_perm_p(s_lr, lab, ystr, seed=c["seed"] + 7),
                   auc_oracle=auc(s_or, lab), noise_sd_emp=float(eta.std()))
        print(json.dumps(row), flush=True)
        rows.append(row)
    keys = [k for k in rows[0] if k.startswith("auc") or k == "noise_sd_emp"]
    summ = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summ.update({f"n_{k}_lt05": int(sum(r[k] < 0.05 for r in rows)) for k in ("p_json", "p_global", "p_strat",
                                                                                "p_strat_lr")})
    summ["sigma_C"] = s_c
    from math import erf, sqrt
    summ["oracle_theory"] = 0.5 * (1 + erf(1 / (sqrt(2) * s_c) / sqrt(2)))
    print("SUMMARY", json.dumps(summ))
    json.dump({"rows": rows, "summary": summ}, open(os.path.join(OUT, f"attack_{DS}_{REG}_eps{EPS}.json"), "w"),
              indent=1)
