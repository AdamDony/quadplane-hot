"""Measured input of the rotor and pusher error recursions along backup rollouts (Lemma 1): d_k = e_{k+1} - [M(q_{k+1}) z_k]_1,
over rollouts of 20 s from the settled neighbourhood for the full plant set, and the resulting bounds with the certified gains."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, bsf
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "..", "design"); M, G, dt = PL.M, PL.G, PL.DT
lmi = json.load(open(os.path.join(D, "loop_lmi.json")))
rng = np.random.default_rng(23); P = bsf.plant_set(64, 0, reduced=False); n = len(P["CL0"]); TERM = bsf.TERM
sup = dict(d_r=0.0, d_c=0.0, e_r_late=0.0, e_c_late=0.0, gam_late_deg=0.0, rate_limit_active_late=0)
pairs = 0
for _ in range(25):
    V = rng.uniform(*TERM["V"]); gam = rng.uniform(-TERM["gam_abs"], TERM["gam_abs"]); al = rng.uniform(*TERM["al"]); th = al + gam; Tc = np.clip(bsf.tc_trim(V) + rng.uniform(-4, 4), 0, PL.K_C)
    X = np.repeat(np.array([V, gam, th, Tc, 0.0])[None], n, 0); L, Dr = PL.aero(V, al, P); X[:, 4] = np.clip((rng.uniform(*TERM["lift"], n) * M * G * np.cos(gam) - L - Tc * np.sin(al)) / np.cos(al), 0, 118)
    Up = np.column_stack([np.full(n, th) + rng.uniform(-0.03, 0.03, n), np.full(n, Tc) + rng.uniform(-0.5, 0.5, n), X[:, 4] + rng.uniform(-3, 3, n)]); inC = (bsf.terminal(X, P) >= 0).all(1) & (bsf.constraints(X, P) - bsf.MARGIN >= 0).all(1)
    if inC.sum() == 0: continue
    Pi = {k: v[inC] for k, v in P.items()}; Xi = X[inC]; Ui = Up[inC]; pairs += int(inC.sum())
    ar = np.exp(-Pi["lam_r"] * dt); ac = np.exp(-Pi["lam_c"] * dt); prev = None
    for k in range(400):
        gd = bsf.gamma_dot(Xi, Pi); vd = bsf.V_dot(Xi, Pi); r = np.clip(-bsf.K_GD * Xi[:, 1], *bsf.GD_REF); al = Xi[:, 2] - Xi[:, 1]
        a_ref = np.clip(bsf.K_V_B * (np.clip(Xi[:, 0], *bsf.V_BAND) - Xi[:, 0]), -bsf.A_MAX_B, bsf.A_MAX_B)
        e_r = r - gd; e_c = a_ref - vd; q_r = np.cos(al) / (M * np.maximum(Xi[:, 0], 1.0)); q_c = np.cos(al) / M
        s_r = Pi["beta_r"] * Ui[:, 2] - Xi[:, 4]; s_c = Pi["beta_c"] * Ui[:, 1] - Xi[:, 3]
        if prev is not None:
            pe_r, ps_r, pe_c, ps_c = prev
            d_r = e_r - ((1 - q_r * (1 - ar) * Pi["beta_r"] * bsf.K_R) * pe_r - q_r * (1 - ar) * ps_r)
            d_c = e_c - ((1 - q_c * (1 - ac) * Pi["beta_c"] * bsf.K_C_B) * pe_c - q_c * (1 - ac) * ps_c)
            if k > 20:
                sup["d_r"] = max(sup["d_r"], float(np.abs(d_r).max())); sup["d_c"] = max(sup["d_c"], float(np.abs(d_c).max()))
                sup["e_r_late"] = max(sup["e_r_late"], float(np.abs(e_r).max())); sup["e_c_late"] = max(sup["e_c_late"], float(np.abs(e_c).max())); sup["gam_late_deg"] = max(sup["gam_late_deg"], float(np.degrees(np.abs(Xi[:, 1]).max())))
                sup["rate_limit_active_late"] += int((np.abs(bsf.K_R * e_r) > PL.DU[2]).sum())
        Ub = bsf.backup(Xi, Ui, gd, vd)
        prev = (e_r, s_r, e_c, s_c); Xi = PL.step(Xi, Ub, Pi); Ui = Ub
out = dict(pairs=pairs, plants=n, sup=sup, bound_e_r=lmi["rotor_grid"]["iss_gain"] * sup["d_r"], bound_e_c=lmi["pusher"]["iss_gain"] * sup["d_c"],
           bound_gamma_deg=float(np.degrees(lmi["rotor_grid"]["iss_gain"] * sup["d_r"] / bsf.K_GD)), k_gamma=bsf.K_GD)
json.dump(out, open(os.path.join(D, "settle_bounds.json"), "w"), indent=1); print(json.dumps(out, indent=1))
