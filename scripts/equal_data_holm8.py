"""Holm over the eight primary comparisons (E1-E4 in groups F and S) of equal_data amendment 4, read from the
ten-seed statistics file written by experiments/equal_data_stats.py. Nothing is recomputed from scores."""
import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument("--stats", default="results/deep_prompts/equal_data_s10_stats.json")
ap.add_argument("--out", default="results/deep_prompts/equal_data_s10_holm8.json")
a = ap.parse_args()
d = json.load(open(a.stats, encoding="utf-8"))
rows = []
for g in ("F", "S"):
    for name, v in d["groups"][g]["primary"].items():
        p = v["pooled"]
        rows.append({"group": g, "hypothesis": name.split()[0], "name": name, "diff_pp": p["diff_pp"],
                     "ci95_pp": p["ci95_pp"], "p": p["p"], "settings_won": p["settings_won"]})
order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
m, run = len(rows), 0.0
for k, i in enumerate(order):
    run = max(run, min(1.0, (m - k) * rows[i]["p"]))
    rows[i]["p_holm8"] = round(run, 6)
for r in rows:
    r["supported"] = bool(r["p_holm8"] < 0.05 and r["diff_pp"] > 0)
out = {"protocol": "results/deep_prompts/equal_data_protocol_amendment4.json", "source": a.stats,
       "runs_started": d.get("runs_started"), "seeds": d.get("seeds"), "family": "Holm over E1-E4 x {F, S}",
       "written": time.strftime("%Y-%m-%dT%H:%M:%S"), "comparisons": rows,
       "supported": sum(r["supported"] for r in rows)}
json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
for r in rows:
    print(f'{r["group"]} {r["hypothesis"]} {r["diff_pp"]:+.2f} [{r["ci95_pp"][0]:+.2f}; {r["ci95_pp"][1]:+.2f}] '
          f'p {r["p"]:.4f} Holm8 {r["p_holm8"]:.4f} {"yes" if r["supported"] else "no"}')
