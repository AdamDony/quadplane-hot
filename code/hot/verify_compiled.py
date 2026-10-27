"""The compiled certificate (bsf_fast) against the interpreted one (bsf.check_numpy): same decision on states along
recorded transitions, and recorded episodes reproduced exactly with the compiled module. Writes results/verify_compiled.json."""
import os, sys, json, time, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, evaluate as E, bsf, campaign_rev as R
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results")
rows = {}
for f in ("hot_nominal_replay.json", "hot_cross_a.json"):
    for r in json.load(open(os.path.join(RES, f))): rows[(r["cell"], r["rho0"], r["plant_id"])] = r
P = PL.sample_box(100, np.random.default_rng(0)); same_dec = 0; n_dec = 0; episodes = []
rng = np.random.default_rng(1)
for cell, pid, rho in (("nominal", -1, (6.0, 15.0)), ("nominal", -1, (15.0, 6.0)), ("cross", 4, (6.0, 15.0)), ("cross", 17, (15.0, 6.0)), ("cross", 3, (15.0, 6.0))):
    P1 = PL.nominal(1) if pid < 0 else E.one_plant(P, pid); bsf.USE_FAST = True
    r = E.run_episode(R.make("hot"), P1, rho[0], rho[1], n_steps=400); m = r["metrics"]; old = rows[(cell, rho[0], pid)]
    same = all(abs((m[k] if np.isfinite(m[k]) else -1) - (old[k] if np.isfinite(old[k]) else -1)) < 1e-9 for k in ("t_target", "lf_min", "al_max_deg", "viol_pct", "energy_Wh")) and m["interventions"] == old["interventions"]
    episodes.append(dict(cell=cell, plant=pid, rho0=rho[0], identical=bool(same)))
    # decisions on states of this episode and on perturbed commands, compiled against interpreted
    F = bsf.Filter(n_samples=64, reduced=True); X, U = r["X"], r["U"]
    for k in range(1, len(X), 5):
        x, up = X[k], U[k - 1]
        for u in (U[k], up + rng.uniform(-1, 1, 3) * PL.DU):
            u = np.clip(u, PL.U_MIN, PL.U_MAX)
            bsf.USE_FAST = True; a = F.check(x, up, u)[0]; bsf.USE_FAST = False; b = F.check(x, up, u)[0]; bsf.USE_FAST = True
            n_dec += 1; same_dec += int(bool(a) == bool(b))
    print(cell, pid, rho, "episode identical:", same, "decisions %d/%d" % (same_dec, n_dec), flush=True)
out = dict(decisions=n_dec, same=same_dec, episodes=episodes)
json.dump(out, open(os.path.join(RES, "verify_compiled.json"), "w"), indent=1); print(out)
