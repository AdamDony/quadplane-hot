"""Which constraints do gusts violate? Per-constraint share of samples in violation for HOT (with the module) and the
gain-scheduled PID at gust levels 0.5, 1.0 and 1.5 m/s, nominal plant, 10 seeds, both transitions; also the share of
samples in which the gust alone moves the angle of attack seen by the wing by more than the alpha margin."""
import os, sys, json, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, evaluate as E, bsf
from hot.campaign_rev import make
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results")
NAMES = ["lift", "alpha", "theta_hi", "theta_lo", "gamma_hi", "gamma_lo", "sink", "V_min"]
out = {}
for ctrl_name in ("hot", "gspid"):
    for g in (0.5, 1.0, 1.5):
        V = np.zeros(8); n = 0; dal = []; per_run = []
        for sd in range(10):
            for rho in ((6.0, 15.0), (15.0, 6.0)):
                P1 = PL.nominal(1); r = E.run_episode(make(ctrl_name), P1, rho[0], rho[1], n_steps=400, gust_sigma=g, seed=sd)
                X = r["X"]; C = bsf.constraints(X, P1); V += (C < 0).sum(0); n += len(X)
                dal += list(np.degrees(np.abs(np.arctan(r["gust"][:len(X)] / np.maximum(X[:, 0], 1.0)))))
                per_run.append(float(100 * np.mean(C.min(1) < 0)))
        out[f"{ctrl_name}_gust{g}"] = dict(share_pct={k: float(100 * v / n) for k, v in zip(NAMES, V)}, any_pct=float(np.mean(per_run)), gust_dalpha_deg_median=float(np.median(dal)), gust_dalpha_deg_p95=float(np.percentile(dal, 95)))
        print(ctrl_name, g, out[f"{ctrl_name}_gust{g}"], flush=True)
json.dump(out, open(os.path.join(RES, "gust_diag.json"), "w"), indent=1)
