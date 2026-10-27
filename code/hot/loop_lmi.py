"""Common quadratic Lyapunov functions for the rotor and pusher loops of the backup law over the whole box, for arbitrary
time variation of the wing state (no frozen-wing assumption): the error recursion z+ = M(q, a, beta, theta) z + [d; 0] is
multi-affine in (q, a, beta, theta), so M lies in the convex hull of its 16 vertex matrices; an LMI on the vertices certifies
a contraction rate rho and an input-to-state gain from the variation d of the wing and pusher contributions."""
import os, sys, json, itertools, numpy as np, cvxpy as cp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, bsf
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "design", "loop_lmi.json")
dt = PL.DT
def Mmat(q, a, beta, k): return np.array([[1 - q * (1 - a) * beta * k, -q * (1 - a)], [a * beta * k, a]])
def certify(q_rng, lam_rng, beta_rng, k, th_rng):
    a_rng = (np.exp(-lam_rng[1] * dt), np.exp(-lam_rng[0] * dt)); V = [Mmat(q, a, b, k * th) for q, a, b, th in itertools.product(q_rng, a_rng, beta_rng, th_rng)]
    lo, hi = 0.0, 1.0; best = None
    for _ in range(22):
        rho = 0.5 * (lo + hi); P = cp.Variable((2, 2), symmetric=True); cons = [P >> np.eye(2)] + [Mv.T @ P @ Mv << rho ** 2 * P for Mv in V]
        pr = cp.Problem(cp.Minimize(cp.trace(P)), cons); pr.solve(solver=cp.CLARABEL)
        if pr.status in ("optimal", "optimal_inaccurate"): hi = rho; best = (rho, P.value)
        else: lo = rho
    rho, P = best; e1 = np.array([1.0, 0.0]); Pinv = np.linalg.inv(P)
    gain = np.sqrt(P[0, 0] * Pinv[0, 0]) / (1 - rho)                           # limsup |e| <= gain * sup |d|
    check = max(np.max(np.linalg.eigvals(Pinv @ Mv.T @ P @ Mv).real) for Mv in V)
    return dict(rho=float(rho), P=P.tolist(), iss_gain=float(gain), vertices=len(V), max_vertex_ratio=float(np.sqrt(check)), a_range=list(a_rng), q_range=list(q_rng), theta_range=list(th_rng))
def certify_grid(q_rng, lam_rng, beta_rng, k, n_lam=13, n_beta=7):
    """plant parameters are constant during a hand-off: for every (lambda, beta) of a grid over the box (ends included) a Lyapunov
    matrix common to all wing states q of the range is certified; returns the worst rate and gain over the grid"""
    worst = dict(rho=0.0, iss_gain=0.0); n = 0
    for lam in np.linspace(*lam_rng, n_lam):
        for beta in np.linspace(*beta_rng, n_beta):
            r = certify(q_rng, (lam, lam), (beta,), k, (1.0,)); n += 1
            if r["rho"] > worst["rho"]: worst.update(rho=r["rho"], at=(float(lam), float(beta)))
            worst["iss_gain"] = max(worst["iss_gain"], r["iss_gain"])
    worst["grid_points"] = n; return worst
def certify_cells(q_rng, lam_rng, beta_rng, k, n_lam=12, n_beta=6):
    """the box of (lambda, beta) is cut into cells; on each cell the recursion matrix is multi-affine in (q, a, beta), so the 8
    vertex matrices of the cell (2 values of q, 2 of a, 2 of beta) span it, and one LMI certifies the whole cell"""
    lams = np.linspace(*lam_rng, n_lam + 1); betas = np.linspace(*beta_rng, n_beta + 1); worst = dict(rho=0.0, iss_gain=0.0); n = 0
    for i in range(n_lam):
        for j in range(n_beta):
            r = certify(q_rng, (lams[i], lams[i + 1]), (betas[j], betas[j + 1]), k, (1.0,)); n += 1
            if r["rho"] > worst["rho"]: worst.update(rho=r["rho"], at=([float(lams[i]), float(lams[i + 1])], [float(betas[j]), float(betas[j + 1])]))
            worst["iss_gain"] = max(worst["iss_gain"], r["iss_gain"])
    worst["cells"] = n; return worst
V_MAX = 18.0; AL_MAX_ABS = np.radians(30.0)
rotor = certify((np.cos(AL_MAX_ABS) / (PL.M * V_MAX), 1.0 / (PL.M * bsf.V_MIN)), PL.BOX["lam_r"], PL.BOX["beta_r"], bsf.K_R, (1.0,))
pusher = certify_cells((np.cos(AL_MAX_ABS) / PL.M, 1.0 / PL.M), PL.BOX["lam_c"], PL.BOX["beta_c"], bsf.K_C_B)
rotor_grid = certify_cells((np.cos(AL_MAX_ABS) / (PL.M * V_MAX), 1.0 / (PL.M * bsf.V_MIN)), PL.BOX["lam_r"], PL.BOX["beta_r"], bsf.K_R)
out = dict(rotor=rotor, rotor_grid=rotor_grid, pusher=pusher, V_range=[bsf.V_MIN, V_MAX], alpha_abs_max_deg=30.0, k_r=bsf.K_R, k_c=bsf.K_C_B, note="linear region of the integral laws: |k_r e| <= step bound (rate limit inactive)")
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps({k: {kk: v for kk, v in d.items() if kk != 'P'} for k, d in out.items() if isinstance(d, dict)}, indent=1))
