"""Assumption 1 on the settled neighbourhood, with the command memory of the backup law.

Part 1. Along the transitions flown by HOT with the module (nominal plant and ten unseen plants, both directions), the
certificate of every applied command is rolled out over the online plant set; for every rollout that ends in C the gap
between the backup command and the state at the end, (theta_sp - theta, Tc^c - Tc, Tr^c - Tr), is recorded.
Part 2. Pairs (state, previous command) are drawn with the state uniformly in C (with the verification margins) and the
previous command uniformly in the gap box of Part 1 (enlarged by 25 %), and plants uniformly from the union of the online
set and the full vertex set; each pair is rolled out under the backup law for 20 s on its plant (five Runge-Kutta
substeps) and must keep c >= 0 at every sample. Writes design/settle_verify.json."""
import os, sys, json, time, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hot import plant as PL, bsf, evaluate as E
from hot.campaign_rev import make
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "..", "design")
M, G = PL.M, PL.G
def end_gaps(x, u, P, Hmax=bsf.H_BACKUP):
    """certificate rollout of command u from x over plant set P (as bsf.check_numpy); returns gaps at the end if certified"""
    n = len(P["CL0"]); X = np.repeat(x[None], n, 0); U = np.repeat(u[None], n, 0)
    X = PL.step(X, U, P, sub=bsf.SUB); margin = (bsf.constraints(X, P) - bsf.MARGIN).min(); Up = U
    for k in range(Hmax):
        if margin < 0: return None
        if bsf.terminal(X, P).min() >= 0: return np.column_stack([Up[:, 0] - X[:, 2], Up[:, 1] - X[:, 3], Up[:, 2] - X[:, 4]])
        Ub = bsf.backup(X, Up, bsf.gamma_dot(X, P), bsf.V_dot(X, P)); X = PL.step(X, Ub, P, sub=bsf.SUB); Up = Ub
        margin = min(margin, (bsf.constraints(X, P) - bsf.MARGIN).min())
    if margin >= 0 and bsf.terminal(X, P).min() >= 0: return np.column_stack([Up[:, 0] - X[:, 2], Up[:, 1] - X[:, 3], Up[:, 2] - X[:, 4]])
    return None
t0 = time.time()
# ---------------- Part 1
Pon = bsf.plant_set(64, 0, reduced=True); gaps = []; ncert = 0
Pc = PL.sample_box(100, np.random.default_rng(0))
for i in range(-1, 10):
    P1 = PL.nominal(1) if i < 0 else E.one_plant(Pc, i)
    for rho in ((6.0, 15.0), (15.0, 6.0)):
        r = E.run_episode(make("hot"), P1, rho[0], rho[1], n_steps=400)
        X, U = r["X"], r["U"]
        for k in range(0, len(X) - 1, 4):
            g = end_gaps(X[k], U[k + 1], Pon)
            if g is not None: gaps.append(np.abs(g).max(0)); ncert += 1
gaps = np.array(gaps); gmax = gaps.max(0); gq = np.percentile(gaps, 99, axis=0)
print("part 1: %d certificates, max gaps theta %.4f rad, Tc %.2f N, Tr %.2f N (%.0f s)" % (ncert, gmax[0], gmax[1], gmax[2], time.time() - t0), flush=True)
# ---------------- Part 2
box = 1.25 * gmax
Pfull = bsf.plant_set(64, 0, reduced=False)
Pall = {k: np.concatenate([Pon[k], Pfull[k]]) for k in PL.KEYS}; nP = len(Pall["CL0"])
rng = np.random.default_rng(31); TERM = bsf.TERM; pairs = 0; fails = 0; worst = np.inf; batches = 0
while pairs < 30000 and batches < 4000:
    batches += 1; B = 512
    idx = rng.integers(0, nP, B); Pi = {k: v[idx] for k, v in Pall.items()}
    V = rng.uniform(*TERM["V"], B); gam = rng.uniform(-TERM["gam_abs"], TERM["gam_abs"], B); al = rng.uniform(*TERM["al"], B); th = al + gam
    Tc = np.clip(bsf.tc_trim(V) + rng.uniform(-4, 4, B), 0, PL.K_C)
    L, Dr = PL.aero(V, al, Pi); Tr = np.clip((rng.uniform(*TERM["lift"], B) * M * G * np.cos(gam) - L - Tc * np.sin(al)) / np.cos(al), 0, PL.K_R)
    X = np.column_stack([V, gam, th, Tc, Tr])
    Up = np.column_stack([th + rng.uniform(-box[0], box[0], B), Tc + rng.uniform(-box[1], box[1], B), Tr + rng.uniform(-box[2], box[2], B)])
    Up = np.clip(Up, PL.U_MIN, PL.U_MAX)
    ok = (bsf.terminal(X, Pi) >= 0).all(1) & (bsf.constraints(X, Pi) - bsf.MARGIN >= 0).all(1)
    if ok.sum() == 0: continue
    Pi = {k: v[ok] for k, v in Pi.items()}; X = X[ok]; Up = Up[ok]; pairs += int(ok.sum()); cmin = np.full(len(X), np.inf)
    for k in range(400):
        Ub = bsf.backup(X, Up, bsf.gamma_dot(X, Pi), bsf.V_dot(X, Pi)); X = PL.step(X, Ub, Pi); Up = Ub
        cmin = np.minimum(cmin, bsf.constraints(X, Pi).min(1))
    fails += int((cmin < 0).sum()); worst = min(worst, float(cmin.min()))
eps = 1 - 0.01 ** (1 / pairs) if fails == 0 else float("nan")
out = dict(part1=dict(certificates=ncert, gap_max=gmax.tolist(), gap_p99=gq.tolist()), gap_box=box.tolist(), pairs=pairs, failures=fails, worst_margin=worst, plants=nP, horizon_s=20, eps=eps, beta=0.01)
json.dump(out, open(os.path.join(D, "settle_verify.json"), "w"), indent=1); print(json.dumps(out, indent=1), "%.0f s" % (time.time() - t0))
