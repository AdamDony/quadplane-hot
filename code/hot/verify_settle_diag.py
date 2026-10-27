"""Diagnose the failures of Part 2 of verify_settle.py: which plant set, which constraint, which command gap."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, bsf
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "design")
sv = json.load(open(os.path.join(D, "settle_verify.json"))); gmax = np.array(sv["part1"]["gap_max"])
M, G = PL.M, PL.G; TERM = bsf.TERM
Pon = bsf.plant_set(64, 0, reduced=True); Pfull = bsf.plant_set(64, 0, reduced=False); non = len(Pon["CL0"])
Pall = {k: np.concatenate([Pon[k], Pfull[k]]) for k in PL.KEYS}; nP = len(Pall["CL0"])
NAMES = ["lift", "alpha", "th_hi", "th_lo", "gam_hi", "gam_lo", "sink", "V"]
def run(box_scale, plant_pool, seed, target=30000):
    rng = np.random.default_rng(seed); box = box_scale * gmax; pairs = 0; fails = []; batches = 0
    while pairs < target and batches < 4000:
        batches += 1; B = 512
        idx = rng.choice(plant_pool, B); Pi = {k: v[idx] for k, v in Pall.items()}
        V = rng.uniform(*TERM["V"], B); gam = rng.uniform(-TERM["gam_abs"], TERM["gam_abs"], B); al = rng.uniform(*TERM["al"], B); th = al + gam
        Tc = np.clip(bsf.tc_trim(V) + rng.uniform(-4, 4, B), 0, PL.K_C)
        L, Dr = PL.aero(V, al, Pi); Tr = np.clip((rng.uniform(*TERM["lift"], B) * M * G * np.cos(gam) - L - Tc * np.sin(al)) / np.cos(al), 0, PL.K_R)
        X = np.column_stack([V, gam, th, Tc, Tr]); gap = np.column_stack([rng.uniform(-box[i], box[i], B) for i in range(3)])
        Up = np.clip(np.column_stack([th, Tc, Tr]) + gap, PL.U_MIN, PL.U_MAX)
        ok = (bsf.terminal(X, Pi) >= 0).all(1) & (bsf.constraints(X, Pi) - bsf.MARGIN >= 0).all(1)
        if ok.sum() == 0: continue
        Pi = {k: v[ok] for k, v in Pi.items()}; X0 = X[ok]; X = X0.copy(); Up = Up[ok]; g0 = gap[ok]; idk = idx[ok]; pairs += int(ok.sum())
        cmin = np.full(len(X), np.inf); which = np.full(len(X), -1)
        for k in range(400):
            Ub = bsf.backup(X, Up, bsf.gamma_dot(X, Pi), bsf.V_dot(X, Pi)); X = PL.step(X, Ub, Pi); Up = Ub
            C = bsf.constraints(X, Pi); m = C.min(1); upd = m < cmin; which[upd] = C[upd].argmin(1); cmin = np.minimum(cmin, m)
        for j in np.where(cmin < 0)[0]:
            fails.append(dict(online=bool(idk[j] < non), constraint=NAMES[which[j]], margin=float(cmin[j]), gap=(g0[j] / gmax).round(2).tolist(), x0=X0[j].round(3).tolist(), plant={k: round(float(Pi[k][j]), 3) for k in PL.KEYS}))
    return pairs, fails
out = {}
for name, scale, pool in (("all_1.25", 1.25, np.arange(nP)), ("online_1.25", 1.25, np.arange(non)), ("online_1.0", 1.0, np.arange(non)), ("all_1.0", 1.0, np.arange(nP))):
    p, f = run(scale, pool, 31)
    from collections import Counter
    out[name] = dict(pairs=p, failures=len(f), by_constraint=dict(Counter(x["constraint"] for x in f)), online_share=float(np.mean([x["online"] for x in f])) if f else None, examples=f[:6])
    print(name, p, len(f), out[name]["by_constraint"], out[name]["online_share"], flush=True)
json.dump(out, open(os.path.join(D, "settle_diag.json"), "w"), indent=1)
