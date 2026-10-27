"""Revision experiments: (a) out-of-box curve against the box expansion ratio, (b) sensitivity to the size of the verification
plant set, (c) learned baselines with and without the lift-safety module, (d) model variants that mimic the firmware plant."""
import os, sys, json, time, argparse, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, controllers as C, evaluate as E, net as N, bsf
from hot.campaign import make as make_std
H = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(H, "..", "runs"); RES = os.path.join(H, "..", "results"); os.makedirs(RES, exist_ok=True)
def load_net(arch, tag=None):
    tag = tag or ("hot_v4" if arch == "hot" else f"{arch}_v2"); cfg = json.load(open(os.path.join(RUNS, f"{tag}_config.json")))
    net = N.build(arch, L=cfg["L"], d=cfg["d"], n_blocks=cfg["blocks"], heads=cfg.get("heads", 4)); net.load_state_dict(torch.load(os.path.join(RUNS, f"{tag}_best.pt"))); return net
def make(name):
    if (name.startswith("hot_n") and name[5:].isdigit()) or (name.startswith("hot_full") and name[8:].isdigit()):        # plant-set size variants: hot_n{samples} (reduced vertex set), hot_full{samples} (all 1024 vertices)
        full = name.startswith("hot_full"); k = int(name[8:] if full else name[5:]); return C.HOTController(load_net("hot"), use_filter=True, reduced=not full, n_samples=k)
    if name.startswith("hot_gw"): return C.HOTController(load_net("hot"), use_filter=True, gust_bound=float(name[6:]))      # gust-aware module, bound in m/s
    if name.startswith("hot_dl"): return C.HOTController(load_net("hot"), use_filter=True, deadline_ms=float(name[6:]))      # deadline-capped module
    if name in ("hot15", "hot15_nf"): return C.HOTController(load_net("hot", "hot_v3"), use_filter=(name == "hot15"))   # HOT trained with the budget of the MLP and the LSTM (800 iterations, 15 s)
    if name in ("mlp_f", "lstm_f"): return C.HOTController(load_net(name[:-2]), use_filter=True)
    if name in ("mlp", "lstm"): return C.HOTController(load_net(name), use_filter=False)
    if name in ("ppo_f", "sac_f"):
        from stable_baselines3 import PPO, SAC
        model = (PPO if name == "ppo_f" else SAC).load(os.path.join(RUNS, "ppo_tuned" if name == "ppo_f" else "sac_tuned")); return C.RLController(model, use_filter=True)
    return make_std(name)
def sample_box_log(n, rng, scale):
    """box enlarged by `scale` about its centre: linearly for the lift-curve offset, in the logarithm for the nine positive
    parameters, so that every enlarged plant keeps positive rates, gains and coefficients"""
    P = {}
    for k in PL.KEYS:
        lo, hi = PL.BOX[k]
        if k == "CL0": c, h = 0.5 * (lo + hi), 0.5 * (hi - lo) * scale; P[k] = rng.uniform(c - h, c + h, n)
        else: c, h = np.sqrt(lo * hi), 0.5 * np.log(hi / lo) * scale; P[k] = c * np.exp(rng.uniform(-h, h, n))
    return P
def cells(which, n_plants=30):
    out = []
    if which.startswith("obx"):                                          # out-of-box curve: obx1.0, obx1.25, ... (box enlarged about its centre, in log scale for positive parameters)
        scale = float(which[3:]); rng = np.random.default_rng(1000 + int(round(scale * 100))); P = sample_box_log(n_plants, rng, scale)
        out = [dict(cell=which, P=E.one_plant(P, i), rho=r, plant_id=i) for i in range(n_plants) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which == "setsize":                                             # nominal plant + the first ten cross plants, both directions
        P = PL.sample_box(100, np.random.default_rng(0)); out = [dict(cell="setsize", P=PL.nominal(1), rho=r, plant_id=-1) for r in ((6.0, 15.0), (15.0, 6.0))]
        out += [dict(cell="setsize", P=E.one_plant(P, i), rho=r, plant_id=i) for i in range(10) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which == "cross":
        P = PL.sample_box(100, np.random.default_rng(0)); out = [dict(cell="cross", P=E.one_plant(P, i), rho=r, plant_id=i) for i in range(100) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which == "nominal_dl":
        out = [dict(cell="nominal", P=PL.nominal(1), rho=r, plant_id=-1) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which == "scen":                                               # scenario cell: fresh plants drawn uniformly from the box, both directions
        P = PL.sample_box(n_plants, np.random.default_rng(2026)); out = [dict(cell="scen", P=E.one_plant(P, i), rho=r, plant_id=i) for i in range(n_plants) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which == "scen2":                                              # second scenario sample, drawn after the controller and the module were fixed
        P = PL.sample_box(n_plants, np.random.default_rng(2027)); out = [dict(cell="scen2", P=E.one_plant(P, i), rho=r, plant_id=i) for i in range(n_plants) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which.startswith("gust"):                                       # gust cell at one level: gust1.0 etc., 10 seeds, both directions, nominal plant
        g = float(which[4:]); out = [dict(cell=which, P=PL.nominal(1), rho=r, gust=g, seed=sd, plant_id=-1) for sd in range(10) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which.startswith("noise"):
        nz = float(which[5:]); out = [dict(cell=which, P=PL.nominal(1), rho=r, noise=nz, seed=sd, plant_id=-1) for sd in range(10) for r in ((6.0, 15.0), (15.0, 6.0))]
    elif which == "silgap":                                              # model variants towards the firmware plant: more parasite drag, weaker and slower pusher, slower attitude loop
        base = {k: float(PL.NOM[k]) for k in PL.KEYS}; variants = dict(nominal={}, drag15=dict(CD0=1.5 * base["CD0"]), drag20=dict(CD0=2.0 * base["CD0"]), pusher08=dict(beta_c=0.8), pusherslow=dict(lam_c=1.33), attslow=dict(kappa=0.667), combo=dict(CD0=1.5 * base["CD0"], beta_c=0.8, lam_c=1.33, kappa=0.667))
        for nm, ch in variants.items():
            P1 = {k: np.array([ch.get(k, base[k])]) for k in PL.KEYS}; out += [dict(cell="silgap_" + nm, P=P1, rho=r, plant_id=-1) for r in ((6.0, 15.0), (15.0, 6.0))]
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ctrl"); ap.add_argument("cells", nargs="+"); ap.add_argument("--n", type=int, default=30); ap.add_argument("--steps", type=int, default=400); ap.add_argument("--plant_range", type=int, nargs=2); ap.add_argument("--suffix", default="")
    a = ap.parse_args(); t0 = time.time(); out = os.path.join(RES, f"rev_{a.ctrl}_{'_'.join(a.cells)}{a.suffix}.json")
    results = json.load(open(out)) if os.path.exists(out) else []; done = {(r["cell"], r["rho0"], r["plant_id"], r["seed"]) for r in results}     # resume
    for which in a.cells:
        for c in cells(which, a.n):
            if a.plant_range is not None and c.get("plant_id", -1) >= 0 and not (a.plant_range[0] <= c["plant_id"] < a.plant_range[1]): continue
            if (c["cell"], c["rho"][0], c.get("plant_id", -1), c.get("seed", 0)) in done: continue
            ctrl = make(a.ctrl); r = E.run_episode(ctrl, c["P"], c["rho"][0], c["rho"][1], n_steps=a.steps, gust_sigma=c.get("gust", 0.0), noise_scale=c.get("noise", 0.0), seed=c.get("seed", 0))
            F = getattr(ctrl, "F", None); extra = {}
            if F is not None and len(F.times): tt = np.array(F.times); extra = dict(upd_ms_mean=float(tt.mean()), upd_ms_p99=float(np.percentile(tt, 99)), upd_ms_max=float(tt.max()), certificates=F.stats["certificates"], deadline_hits=F.stats["deadline_hits"])
            rec = dict(ctrl=a.ctrl, cell=c["cell"], rho0=c["rho"][0], rhot=c["rho"][1], plant_id=c.get("plant_id", -1), seed=c.get("seed", 0), n_plants_set=(F.n0 if F is not None else 0), **r["metrics"], **extra)
            results.append(rec); print("%s %s %2.0f->%2.0f plant %3d seed %d: t %5.1f lf_min %.2f al_max %.1f viol %.1f%% interv %d unver %d ms/step %.0f" % (a.ctrl, c["cell"], c["rho"][0], c["rho"][1], rec["plant_id"], rec["seed"], rec["t_target"], rec["lf_min"], rec["al_max_deg"], rec["viol_pct"], rec.get("interventions", 0), rec.get("unverified", 0), rec.get("wall_ms_per_step", 0)), flush=True)
            json.dump(results, open(out, "w"))
    print("done %.0f s" % (time.time() - t0))
if __name__ == "__main__": main()
