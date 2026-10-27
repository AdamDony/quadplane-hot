"""Model variants that move the identified plant towards the firmware aircraft, each started from its own trim
(the firmware run starts from the firmware aircraft's own trim). 30 s of flight, both transitions."""
import os, sys, json, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, evaluate as E
from hot.campaign_rev import make
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results")
base = {k: float(PL.NOM[k]) for k in PL.KEYS}
VAR = dict(nominal={}, drag15=dict(CD0=1.5 * base["CD0"]), wing_low=dict(CL0=PL.BOX["CL0"][0]),
           wing_low_drag15=dict(CL0=PL.BOX["CL0"][0], CD0=1.5 * base["CD0"]),
           combo=dict(CL0=PL.BOX["CL0"][0], CD0=1.5 * base["CD0"], beta_c=0.8, kappa=0.667))
out = {}
for nm, ch in VAR.items():
    p = dict(base); p.update(ch); P1 = {k: np.array([p[k]]) for k in PL.KEYS}
    for r0, rt in ((6.0, 15.0), (15.0, 6.0)):
        x0, u0 = PL.trim(r0, p)
        r = E.run_episode(make("hot"), P1, r0, rt, n_steps=600, seed=0, x0=x0, u0=u0); X = r["X"]; m = r["metrics"]
        def t_band(w):
            i = np.where(np.abs(X[:, 0] - rt) <= w)[0]; return float((i[0] + 1) * PL.DT) if len(i) else None
        rec = dict(x0=[float(v) for v in x0], t03=t_band(0.3), t10=t_band(1.0), V20=float(X[399, 0]), V30=float(X[-1, 0]), lf_min=m["lf_min"], viol_pct=m["viol_pct"], interventions=m.get("interventions"))
        out[f"{nm}_{int(r0)}"] = rec; print(nm, r0, "->", rt, rec, flush=True)
json.dump(out, open(os.path.join(RES, "silgap_own.json"), "w"), indent=1)
