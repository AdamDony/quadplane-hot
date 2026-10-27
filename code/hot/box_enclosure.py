"""Finite plant set against the box: covering radius of the online plant set, one-step enclosure of the constraints at the next
state by the vertices against random interior plants along the flown trajectories, and the sampled Lipschitz constant of the
certificate margin with respect to the plant parameters along backup rollouts."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, bsf
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results"); OUT = os.path.join(H, "..", "..", "design", "box_enclosure.json")
lo = np.array([PL.BOX[k][0] for k in PL.KEYS]); hi = np.array([PL.BOX[k][1] for k in PL.KEYS]); W = hi - lo
def Z(P): return (np.column_stack([P[k] for k in PL.KEYS]) - lo) / W
rng = np.random.default_rng(7); Q = rng.uniform(0, 1, (20000, len(PL.KEYS)))
def covering(P):
    Zs = Z(P); d_inf = np.array([np.min(np.max(np.abs(Zs - q), 1)) for q in Q]); d_2 = np.array([np.min(np.linalg.norm(Zs - q, axis=1)) for q in Q]); return dict(n=len(Zs), delta_inf=float(d_inf.max()), delta_inf_mean=float(d_inf.mean()), delta_2=float(d_2.max()))
cov = dict(online=covering(bsf.plant_set(64, 0, reduced=True)), online_n256=covering(bsf.plant_set(256, 0, reduced=True)), full=covering(bsf.plant_set(64, 0, reduced=False)))
# one-step enclosure along the flown nominal trajectories
names = ["lift", "alpha", "th_hi", "th_lo", "gam_hi", "gam_lo", "sink", "Vmin"]; pairs = []
for f in ("traj_hot_6to15.npz", "traj_hot_15to6.npz"):
    d = np.load(os.path.join(RES, f)); X, U = d["X"], d["U"]; pairs += [(X[i], U[i]) for i in range(0, len(U), 2)]
Pv = PL.vertices() if hasattr(PL, "vertices") else bsf.plant_set(0, 0, reduced=False); nv = len(Pv["CL0"]); Pi = PL.sample_box(3000, np.random.default_rng(11)); Po = bsf.plant_set(64, 0, reduced=True)
gap_v = np.full(8, np.inf); gap_o = np.full(8, np.inf); worst_margin_interior = np.full(8, np.inf)
for x, u in pairs:
    cv = bsf.constraints(PL.step(np.repeat(x[None], nv, 0), np.repeat(u[None], nv, 0), Pv), Pv).min(0)
    ci = bsf.constraints(PL.step(np.repeat(x[None], 3000, 0), np.repeat(u[None], 3000, 0), Pi), Pi).min(0)
    co = bsf.constraints(PL.step(np.repeat(x[None], len(Po["CL0"]), 0), np.repeat(u[None], len(Po["CL0"]), 0), Po), Po).min(0)
    gap_v = np.minimum(gap_v, ci - cv); gap_o = np.minimum(gap_o, ci - co); worst_margin_interior = np.minimum(worst_margin_interior, ci)
one = {names[i]: dict(interior_minus_vertices=float(gap_v[i]), interior_minus_online=float(gap_o[i]), margin_m=float(bsf.MARGIN[i])) for i in range(8)}
# sampled Lipschitz constant of the certificate margin (min over the backup rollout of the smallest constraint margin) w.r.t. the normalised plant distance
h = 0.02; Ls = []
rngL = np.random.default_rng(3); idx = rngL.choice(len(pairs), 60, replace=False)
for i in idx:
    x, u = pairs[i]; base = PL.sample_box(150, rngL); Zb = Z(base); dz = rngL.uniform(-1, 1, Zb.shape); dz = dz / np.abs(dz).max(1, keepdims=True) * h; Zp = np.clip(Zb + dz, 0, 1)
    pert = {k: lo[j] + W[j] * Zp[:, j] for j, k in enumerate(PL.KEYS)}; allP = {k: np.concatenate([base[k], pert[k]]) for k in PL.KEYS}; n = 300
    Xs = PL.step(np.repeat(x[None], n, 0), np.repeat(u[None], n, 0), allP, sub=bsf.SUB); Us = np.repeat(u[None], n, 0); marg = (bsf.constraints(Xs, allP) - bsf.MARGIN).min(1)
    for k in range(bsf.H_BACKUP):
        Ub = bsf.backup(Xs, Us, bsf.gamma_dot(Xs, allP), bsf.V_dot(Xs, allP)); Xs = PL.step(Xs, Ub, allP, sub=bsf.SUB); Us = Ub; marg = np.minimum(marg, (bsf.constraints(Xs, allP) - bsf.MARGIN).min(1))
    hh = np.max(np.abs(Zp - Zb), 1); Ls += list(np.abs(marg[150:] - marg[:150]) / np.maximum(hh, 1e-9))
Ls = np.array(Ls); lip = dict(h=h, n=len(Ls), L_max=float(Ls.max()), L_p99=float(np.percentile(Ls, 99)), L_median=float(np.median(Ls)), L_times_delta_online=float(Ls.max() * cov["online"]["delta_inf"]), L_times_delta_n256=float(Ls.max() * cov["online_n256"]["delta_inf"]), L_times_delta_full=float(Ls.max() * cov["full"]["delta_inf"]), margin_lift=float(bsf.MARGIN[0]))
out = dict(covering=cov, one_step=one, lipschitz=lip, n_pairs=len(pairs)); json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
