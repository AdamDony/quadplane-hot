"""Reference for the tuning study: HOT (bare and with the module) on the same 20 validation transitions as rl_study.py."""
import os, sys, json, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, evaluate as E
from hot.campaign_rev import make
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results")
VP = PL.sample_box(10, np.random.default_rng(777)); out = {}
for name in ("hot_nofilter", "hot"):
    rows = []
    for i in range(10):
        for rho in ((6.0, 15.0), (15.0, 6.0)):
            rows.append(E.run_episode(make(name), E.one_plant(VP, i), rho[0], rho[1], n_steps=400)["metrics"])
    t = np.array([r["t_target"] for r in rows])
    out[name] = dict(reached=float(np.mean([r["reached"] for r in rows])), t_mean_capped=float(np.mean(np.where(np.isfinite(t), t, 20.0))), viol_pct=float(np.mean([r["viol_pct"] for r in rows])))
    print(name, out[name], flush=True)
json.dump(out, open(os.path.join(RES, "rl_ref_hot.json"), "w"), indent=1)
