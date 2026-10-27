"""Update-time benchmark: network evaluation (microseconds), safety check (milliseconds), baselines' step times."""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, controllers as C, net as N, bsf
H = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(H, "..", "runs"); RES = os.path.join(H, "..", "..", "results"); os.makedirs(RES, exist_ok=True)
torch.set_num_threads(1)
tag = sys.argv[1] if len(sys.argv) > 1 else "hot_v4"
cfg = json.load(open(os.path.join(RUNS, f"{tag}_config.json"))) if os.path.exists(os.path.join(RUNS, f"{tag}_config.json")) else dict(L=32, d=48, blocks=2, heads=4)
net = N.build("hot", L=cfg["L"], d=cfg["d"], n_blocks=cfg["blocks"], heads=cfg.get("heads", 4)); sd = os.path.join(RUNS, f"{tag}_best.pt"); net.load_state_dict(torch.load(sd)); net.eval()
nom = {k: PL.NOM[k] for k in PL.KEYS}; x0, u0 = PL.trim(6.0, nom)
xw = torch.tensor(np.tile(x0, (1, cfg["L"], 1)), dtype=torch.float32); uw = torch.tensor(np.tile(u0, (1, cfg["L"], 1)), dtype=torch.float32); rt = torch.tensor([15.0])
with torch.no_grad():
    for _ in range(50): net(xw, uw, rt)
    t = time.perf_counter(); n = 500
    for _ in range(n): net(xw, uw, rt)
    eval_us = 1e6 * (time.perf_counter() - t) / n
F = bsf.Filter(n_samples=32, reduced=True); ts = []
for V0 in (6.0, 8.0, 10.0, 12.0, 15.0):
    x, u = PL.trim(V0, nom)
    for _ in range(3): t = time.perf_counter(); F.check(x, u, u); ts.append(1e3 * (time.perf_counter() - t))
out = dict(hot_eval_us=eval_us, check_ms_mean=float(np.mean(ts)), check_ms_max=float(np.max(ts)), params=sum(p.numel() for p in net.parameters()), threads=1, machine="Apple M2, Python")
for name, ctrl in (("threshold", C.Threshold()), ("schedule", C.Schedule()), ("gspid", C.GSPID())):
    ctrl.reset(x0, u0, 15.0); t = time.perf_counter()
    for _ in range(200): ctrl.step(x0, 0.0, 15.0)
    out[f"{name}_us"] = 1e6 * (time.perf_counter() - t) / 200
# full control-loop time per update (window shift, set-membership contraction, network, certificate, bisection when needed) over both nominal transitions
loop = {}
for rho in ((6.0, 15.0), (15.0, 6.0)):
    ctrl = C.HOTController(net, use_filter=True); P1 = PL.nominal(1); x0, u0 = PL.trim(rho[0], nom); ctrl.reset(x0, u0, rho[1]); x = x0.copy(); tt = []
    for k in range(400):
        gd = bsf.gamma_dot(x[None], P1)[0]; vd = bsf.V_dot(x[None], P1)[0]; t = time.perf_counter(); u = ctrl.step(x, gd, rho[1], vd); tt.append(1e3 * (time.perf_counter() - t)); x = PL.step(x[None], u[None], P1)[0]
    tt = np.array(tt); loop["front" if rho[0] < rho[1] else "back"] = dict(mean_ms=float(tt.mean()), p99_ms=float(np.percentile(tt, 99)), max_ms=float(tt.max()), over_50ms_pct=float(100 * np.mean(tt > 50)), interventions=ctrl.F.stats["interventions"])
out["loop"] = loop
# certificate time against the size of the plant set
sz = {}
for name, kw in (("n8", dict(n_samples=8, reduced=True)), ("n32", dict(n_samples=32, reduced=True)), ("n64", dict(n_samples=64, reduced=True)), ("n128", dict(n_samples=128, reduced=True)), ("n256", dict(n_samples=256, reduced=True)), ("full64", dict(n_samples=64, reduced=False))):
    Fz = bsf.Filter(**kw); ts = []
    for V0 in (6.0, 8.0, 10.0, 12.0, 15.0):
        x, u = PL.trim(V0, nom)
        for _ in range(3): t = time.perf_counter(); Fz.check(x, u, u); ts.append(1e3 * (time.perf_counter() - t))
    sz[name] = dict(plants=Fz.n0, check_ms_mean=float(np.mean(ts)), check_ms_max=float(np.max(ts)))
out["setsize"] = sz
# full control loop over ten unseen plants of the cross cell, both transitions (includes the bisection steps of the module)
from hot import evaluate as E
Pc = PL.sample_box(100, np.random.default_rng(0)); tt_all = []; nint = 0; nupd = 0
for i in range(-1, 10):
    P1 = PL.nominal(1) if i < 0 else E.one_plant(Pc, i)
    for rho in ((6.0, 15.0), (15.0, 6.0)):
        ctrl = C.HOTController(net, use_filter=True); x0, u0 = PL.trim(rho[0], nom); ctrl.reset(x0, u0, rho[1]); x = x0.copy()
        for k in range(400):
            gd = bsf.gamma_dot(x[None], P1)[0]; vd = bsf.V_dot(x[None], P1)[0]; t = time.perf_counter(); u = ctrl.step(x, gd, rho[1], vd); tt_all.append(1e3 * (time.perf_counter() - t)); x = PL.step(x[None], u[None], P1)[0]
        nint += ctrl.F.stats["interventions"]; nupd += 400
tt = np.array(tt_all); out["loop_cross"] = dict(mean_ms=float(tt.mean()), p99_ms=float(np.percentile(tt, 99)), max_ms=float(tt.max()), over_50ms_pct=float(100 * np.mean(tt > 50)), interv_pct=100.0 * nint / nupd, updates=int(nupd))
# one certificate: compiled against interpreted implementation (identical decisions), on the trims and on states along the transitions
def cert_times(fast):
    bsf.USE_FAST = fast; Fz = bsf.Filter(n_samples=64, reduced=True); ts = []
    for V0 in (6.0, 8.0, 10.0, 12.0, 15.0):
        x, u = PL.trim(V0, nom)
        for _ in range(5): t = time.perf_counter(); Fz.check(x, u, u); ts.append(1e3 * (time.perf_counter() - t))
    return dict(mean_ms=float(np.mean(ts)), max_ms=float(np.max(ts)), plants=int(Fz.n0), horizon=int(Fz.H))
out["cert_compiled"] = cert_times(True); out["cert_interpreted"] = cert_times(False); bsf.USE_FAST = True
out["rk4_steps_per_certificate"] = out["cert_compiled"]["plants"] * out["cert_compiled"]["horizon"]
json.dump(out, open(os.path.join(RES, "timing.json"), "w"), indent=1); print(json.dumps(out, indent=1))
