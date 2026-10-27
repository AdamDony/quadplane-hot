"""Assumption 1 on the end pairs that the module actually produces: along transitions of HOT with the module, the
certificate of every fifth applied command (--every 5, as used for the article) is rolled out over the plants the module retained at that step; for every
certified command and every retained plant, the backup loop from the end pair (x^(H*), u^(H*)) is continued for 20 s on
that plant (--cont steps, 400 = 20 s by default) and must keep c >= 0 at every sample. Usage: verify_endpairs.py <first cross plant> <last+1> [--nominal]."""
import os, sys, json, time, argparse, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, bsf, evaluate as E
from hot.campaign_rev import make
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "design")
ap = argparse.ArgumentParser(); ap.add_argument("a", type=int); ap.add_argument("b", type=int); ap.add_argument("--nominal", action="store_true"); ap.add_argument("--every", type=int, default=5); ap.add_argument("--cont", type=int, default=400); A = ap.parse_args()
def end_pairs(x, u, P):
    n = len(P["CL0"]); X = np.repeat(x[None], n, 0); U = np.repeat(u[None], n, 0)
    X = PL.step(X, U, P, sub=bsf.SUB); margin = (bsf.constraints(X, P) - bsf.MARGIN).min(); Up = U
    for k in range(bsf.H_BACKUP):
        if margin < 0: return None
        if bsf.terminal(X, P).min() >= 0: return X, Up
        Ub = bsf.backup(X, Up, bsf.gamma_dot(X, P), bsf.V_dot(X, P)); X = PL.step(X, Ub, P, sub=bsf.SUB); Up = Ub
        margin = min(margin, (bsf.constraints(X, P) - bsf.MARGIN).min())
    return (X, Up) if margin >= 0 and bsf.terminal(X, P).min() >= 0 else None
def continue_ok(X, U, P, steps=400):
    """smallest constraint value over the continuation, smallest after the first 20 s, largest state change over the last
    second, and whether the final state lies in the settled neighbourhood"""
    C0 = bsf.constraints(X, P); early = C0.copy(); late = np.full(C0.shape, np.inf); X20 = None      # per pair and per constraint
    for k in range(steps):
        Ub = bsf.backup(X, U, bsf.gamma_dot(X, P), bsf.V_dot(X, P)); X = PL.step(X, Ub, P); U = Ub; c = bsf.constraints(X, P)
        if k < 400: early = np.minimum(early, c)
        else: late = np.minimum(late, c)
        if k == steps - 21: X20 = X.copy()
    cmin = np.minimum(early, late).min(1); drift = np.abs(X - X20).max(1) if X20 is not None else np.full(len(cmin), np.nan)
    closer = (late < early - 1e-9).any(1) if steps > 400 else np.zeros(len(cmin), bool)     # some constraint closer to its bound after 20 s than before
    return cmin, closer, drift, (bsf.terminal(X, P) >= 0).all(1)
t0 = time.time(); Pc = PL.sample_box(100, np.random.default_rng(0)); res = []
plants = ([-1] if A.nominal else []) + list(range(A.a, A.b))
for i in plants:
    P1 = PL.nominal(1) if i < 0 else E.one_plant(Pc, i)
    for rho in ((6.0, 15.0), (15.0, 6.0)):
        nom = {k: PL.NOM[k] for k in PL.KEYS}; x0, u0 = PL.trim(rho[0], nom)
        ctrl = make("hot"); ctrl.reset(x0, u0, rho[1]); x = x0.copy(); u_prev = u0.copy(); ncert = 0; npairs = 0; nfail = 0; worst = np.inf; late = 0; drift = 0.0; unsettled = 0
        for k in range(400):
            gd = bsf.gamma_dot(x[None], P1)[0]; vd = bsf.V_dot(x[None], P1)[0]
            u = ctrl.step(x, gd, rho[1], vd)
            if k % A.every == 0:
                F = ctrl.F; P = {kk: v[F.alive] for kk, v in F.P0.items()}
                ep = end_pairs(x, u, P)
                if ep is not None:
                    cm, cl, dr, st = continue_ok(ep[0], ep[1], P, A.cont); ncert += 1; npairs += len(cm); nfail += int((cm < 0).sum()); worst = min(worst, float(cm.min()))
                    late += int(cl.sum()); drift = max(drift, float(np.nanmax(dr))); unsettled += int((~st).sum())
            x = PL.step(x[None], u[None], P1)[0]; u_prev = u
        res.append(dict(plant=i, rho0=rho[0], certificates=ncert, end_pairs=npairs, failures=nfail, worst=worst, closer_after_20s=late, drift_last_1s=drift, unsettled_at_end=unsettled, cont_steps=A.cont))
        print(i, rho, ncert, npairs, nfail, round(worst, 4), "%.0f s" % (time.time() - t0), flush=True)
json.dump(res, open(os.path.join(D, f"endpairs_{A.a}_{A.b}{'_nom' if A.nominal else ''}{'' if A.cont == 400 else '_c%d' % A.cont}.json"), "w"), indent=1)
