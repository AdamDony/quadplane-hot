"""Tuning study of PPO and SAC: learning curves (figdata/rl_curves.dat), table (paper/tables/rl.tex) and summary
(results/rl_study_summary.json) from runs/rl_study/*.json."""
import os, glob, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(H, "..", ".."); RS = os.path.join(H, "..", "runs", "rl_study")
runs = []
for f in sorted(glob.glob(os.path.join(RS, "*.json"))):
    d = json.load(open(f))
    if not d.get("hist"): continue
    runs.append(d)
def tag(d): return "%s_lr%g_s%d" % (d["algo"], d["lr"], d["seed"])
# learning curves on a common grid of environment steps (100k)
grid = sorted({h["steps"] for d in runs for h in d["hist"]})
with open(os.path.join(ROOT, "figdata", "rl_curves.dat"), "w") as g:
    cols = [tag(d).replace(".", "p").replace("-", "m") for d in runs]; g.write("steps " + " ".join(f"{c}_reached {c}_t {c}_viol" for c in cols) + "\n")
    for s in grid:
        vals = []
        for d in runs:
            h = {x["steps"]: x for x in d["hist"]}.get(s)
            vals += ["%.4f %.3f %.3f" % (h["reached"], h["t_mean_capped"], h["viol_pct"]) if h else "nan nan nan"]
        g.write("%d " % s + " ".join(vals) + "\n")
# summary: best validation checkpoint per run (most transitions reached, then shortest capped mean time)
summ = []
for d in runs:
    hs = d["hist"]; b = max(hs, key=lambda h: (h["reached"], -h["t_mean_capped"])); last = hs[-1]
    summ.append(dict(tag=tag(d), algo=d["algo"], lr=d["lr"], seed=d["seed"], steps=last["steps"], wall_min=last["wall_min"], best_steps=b["steps"], best_reached=b["reached"], best_t=b["t_mean_capped"], best_viol=b["viol_pct"], last_reached=last["reached"], last_t=last["t_mean_capped"], last_viol=last["viol_pct"]))
json.dump(summ, open(os.path.join(ROOT, "results", "rl_study_summary.json"), "w"), indent=1)
with open(os.path.join(ROOT, "paper", "tables", "rl.tex"), "w") as g:
    g.write("\\begin{tabular}{lcccccc}\\toprule\n & learning & & steps & \\multicolumn{3}{c}{best validation checkpoint}\\\\\\cmidrule(lr){5-7}\n algorithm & rate & seed & [$10^6$] & reached & mean $t$ [s] & viol.\\ [\\%]\\\\\\midrule\n")
    for r in sorted(summ, key=lambda r: (r["algo"], r["lr"], r["seed"])):
        g.write(" %s & $%s$ & %d & %.1f & %.2f & %.1f & %.2f\\\\\n" % (r["algo"].upper(), ("%.0e" % r["lr"]).replace("e-0", "\\cdot10^{-") + "}", r["seed"], r["steps"] / 1e6, r["best_reached"], r["best_t"], r["best_viol"]))
    g.write("\\bottomrule\\end{tabular}\n")
for r in summ: print(r)
