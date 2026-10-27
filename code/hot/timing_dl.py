"""Complete update time with a deadline on the module (idle machine, one core): the nominal plant and ten unseen plants,
both transitions, for deadlines of 20, 30 and 40 ms; also the success and violations with the deadline.
Writes results/timing_dl.json."""
import os, sys, json, time, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, controllers as C, evaluate as E, bsf
from hot.campaign_rev import load_net
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results")
net = load_net("hot"); nom = {k: PL.NOM[k] for k in PL.KEYS}; Pc = PL.sample_box(100, np.random.default_rng(0)); out = {}
for dl in (None, 20.0, 30.0, 40.0):
    tt = []; hits = 0; reached = []; viol = 0
    for i in range(-1, 10):
        P1 = PL.nominal(1) if i < 0 else E.one_plant(Pc, i)
        for rho in ((6.0, 15.0), (15.0, 6.0)):
            ctrl = C.HOTController(net, use_filter=True, deadline_ms=dl); x0, u0 = PL.trim(rho[0], nom); ctrl.reset(x0, u0, rho[1]); x = x0.copy(); t_t = None; vio = False
            for k in range(400):
                gd = bsf.gamma_dot(x[None], P1)[0]; vd = bsf.V_dot(x[None], P1)[0]
                t = time.perf_counter(); u = ctrl.step(x, gd, rho[1], vd); tt.append(1e3 * (time.perf_counter() - t))
                x = PL.step(x[None], u[None], P1)[0]
                if bsf.constraints(x[None], P1)[0].min() < 0: vio = True
                if t_t is None and abs(x[0] - rho[1]) <= 0.3: t_t = (k + 1) * PL.DT
            hits += ctrl.F.stats["deadline_hits"]; reached.append(t_t is not None); viol += int(vio)
    tt = np.array(tt); key = "none" if dl is None else "%.0f" % dl
    out[key] = dict(mean_ms=float(tt.mean()), p99_ms=float(np.percentile(tt, 99)), max_ms=float(tt.max()), over_50ms_pct=float(100 * np.mean(tt > 50)), deadline_hit_pct=100.0 * hits / len(tt), reached=float(np.mean(reached)), violating_transitions=viol, updates=int(len(tt)))
    print(key, out[key], flush=True)
json.dump(out, open(os.path.join(RES, "timing_dl.json"), "w"), indent=1)
