"""Figure data of the certificate: at an intervention of the nominal front transition, the backup rollouts over the online plant
set for the network command (rejected) and for the returned command (certified)."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); torch.set_num_threads(1)
from hot import plant as PL, bsf, evaluate as E, campaign_rev as R
FD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figdata")
ctrl = R.make("hot"); F = ctrl.F; events = []
orig = F._filter
def spy(x, u_prev, u_nn, gd, vd, nb, t0):
    u, act = orig(x, u_prev, u_nn, gd, vd, nb, t0)
    if act: events.append(dict(k=F.stats["steps"], x=x.copy(), u_prev=u_prev.copy(), u_nn=u_nn.copy(), u=u.copy(), alive=F.alive.copy()))
    return u, act
F._filter = spy
P1 = PL.nominal(1); r = E.run_episode(ctrl, P1, 6.0, 15.0, n_steps=400); print("interventions", len(events), [e["k"] for e in events])
ev = events[0]; Pall = F.P0; P = {k: v[ev["alive"]] for k, v in Pall.items()}; n = len(P["CL0"])
def rollout(x, u):
    X = PL.step(np.repeat(x[None], n, 0), np.repeat(u[None], n, 0), P, sub=bsf.SUB); U = np.repeat(u[None], n, 0); out = [X.copy()]
    for k in range(bsf.H_BACKUP):
        Ub = bsf.backup(X, U, bsf.gamma_dot(X, P), bsf.V_dot(X, P)); X = PL.step(X, Ub, P, sub=bsf.SUB); U = Ub; out.append(X.copy())
        if (bsf.terminal(X, P) >= 0).all() and k > 40: break
    return np.array(out)
res = {}
for name, u in (("rejected", ev["u_nn"]), ("certified", ev["u"])):
    T = rollout(ev["x"], u); al = np.degrees(T[:, :, 2] - T[:, :, 1]); th = np.degrees(T[:, :, 2]); V = T[:, :, 0]; lf = np.stack([PL.lift_fraction(T[j], P) for j in range(len(T))]); gam = np.degrees(T[:, :, 1])
    cm = np.stack([(bsf.constraints(T[j], P) - bsf.MARGIN).min(1) for j in range(len(T))]); bad = (cm.min(0) < 0)
    which = np.bincount(np.stack([np.argmin(bsf.constraints(T[j], P) - bsf.MARGIN, 1) for j in range(len(T))]).ravel()[(np.stack([(bsf.constraints(T[j], P) - bsf.MARGIN).min(1) for j in range(len(T))]) < 0).ravel()], minlength=8).tolist()
    res[name] = dict(binding=which, th_min=float(th.min()), n=n, violating=int(bad.sum()), steps=len(T), min_margin=float(cm.min()), al_max=float(al.max()), lf_min=float(lf.min()))
    with open(os.path.join(FD, f"cert_{name}.dat"), "w") as fh:
        fh.write("t alpha lf gam theta V bad\n")
        for i in range(n):
            for j in range(len(T)): fh.write("%.2f %.3f %.4f %.3f %.3f %.3f %d\n" % (j * PL.DT, al[j, i], lf[j, i], gam[j, i], th[j, i], V[j, i], int(bad[i])))
            fh.write("\n")
res["event"] = dict(k=ev["k"], t=ev["k"] * PL.DT, V=float(ev["x"][0]), gam_deg=float(np.degrees(ev["x"][1])), alpha_deg=float(np.degrees(ev["x"][2] - ev["x"][1])), u_nn=ev["u_nn"].tolist(), u=ev["u"].tolist(), u_prev=ev["u_prev"].tolist())
json.dump(res, open(os.path.join(FD, "cert_summary.json"), "w"), indent=1); print(json.dumps(res, indent=1))
