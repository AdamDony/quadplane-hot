"""Compiled certificate of the lift-safety module (numba): the same backup rollout, constraints and settled-set test as
bsf.Filter.check, written as scalar loops over plants and steps so that one certificate costs a few milliseconds."""
import numpy as np
from numba import njit, prange, set_num_threads
from . import plant as PL, bsf
_K = PL.KEYS
C = dict(M=PL.M, G=PL.G, RHO=PL.RHO, S=PL.S, AL_STALL=PL.AL_STALL, AL_NEG=PL.AL_NEG, K_POST=PL.K_POST, DT=PL.DT)
CONST = np.array([PL.M, PL.G, PL.RHO, PL.S, PL.AL_STALL, PL.AL_NEG, PL.K_POST, PL.DT,
                  bsf.K_GD, bsf.GD_REF[0], bsf.GD_REF[1], bsf.TAU_LEAD, bsf.AL_BK[0], bsf.AL_BK[1], PL.DU[0], PL.DU[1], PL.DU[2],
                  PL.U_MIN[0], PL.U_MAX[0], PL.K_R, PL.K_C, bsf.K_R, bsf.K_V_B, bsf.A_MAX_B, bsf.K_C_B, bsf.V_BAND[0], bsf.V_BAND[1],
                  bsf.KL, PL.AL_MAX, PL.TH_MAX, PL.TH_MIN, PL.GAM_MAX, PL.GAM_MIN, bsf.GD_LIM, bsf.V_MIN,
                  bsf.TERM["lift"][0], bsf.TERM["lift"][1], bsf.TERM["gam_abs"], bsf.TERM["gd_abs"], bsf.TERM["al"][0], bsf.TERM["al"][1], bsf.TERM["V"][0], bsf.TERM["V"][1], bsf.TERM["vd_abs"]])
VT = bsf._VT.copy(); AT = bsf._AT.copy()
def pack(P): return np.ascontiguousarray(np.column_stack([np.asarray(P[k], float) for k in _K]))
@njit(cache=True)
def _aero(V, al, p, c):
    qb = 0.5 * c[2] * V * V; al_c = min(max(al, c[5]), c[4]); ex = abs(al - al_c)
    if al > c[4]: CL = p[0] + p[1] * c[4] - c[6] * ex
    elif al < c[5]: CL = p[0] + p[1] * c[5] + c[6] * ex
    else: CL = p[0] + p[1] * al
    CD = p[2] + p[3] * CL ** 2 + 1.5 * ex ** 2
    return qb * c[3] * CL, qb * c[3] * CD
@njit(cache=True, inline='always')
def _fs(V, gam, th, Tc, Tr, u0, u1, u2, p, w, c):
    M = c[0]; G = c[1]; Vs = max(V, 1.0); al = th - gam
    L, D = _aero(Vs, al + (np.arctan2(w, Vs) if w != 0.0 else 0.0), p, c); ca = np.cos(al); sa = np.sin(al)
    return ((Tc * ca - D - Tr * sa - M * G * np.sin(gam)) / M, (L + Tc * sa + Tr * ca - M * G * np.cos(gam)) / (M * Vs),
            p[4] * (p[5] * u0 - th), p[6] * (p[8] * u1 - Tc), p[7] * (p[9] * u2 - Tr))
@njit(cache=True)
def _step_into(X, i, u0, u1, u2, p, w, sub, c):
    """RK4 with sub substeps on row i of X, in place, scalar arithmetic only"""
    h = c[7] / sub; a0, a1, a2, a3, a4 = X[i, 0], X[i, 1], X[i, 2], X[i, 3], X[i, 4]
    for _ in range(sub):
        k1 = _fs(a0, a1, a2, a3, a4, u0, u1, u2, p, w, c)
        k2 = _fs(a0 + h / 2 * k1[0], a1 + h / 2 * k1[1], a2 + h / 2 * k1[2], a3 + h / 2 * k1[3], a4 + h / 2 * k1[4], u0, u1, u2, p, w, c)
        k3 = _fs(a0 + h / 2 * k2[0], a1 + h / 2 * k2[1], a2 + h / 2 * k2[2], a3 + h / 2 * k2[3], a4 + h / 2 * k2[4], u0, u1, u2, p, w, c)
        k4 = _fs(a0 + h * k3[0], a1 + h * k3[1], a2 + h * k3[2], a3 + h * k3[3], a4 + h * k3[4], u0, u1, u2, p, w, c)
        a0 = a0 + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); a1 = a1 + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        a2 = a2 + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]); a3 = a3 + h / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        a4 = a4 + h / 6 * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4])
    X[i, 0] = a0; X[i, 1] = a1; X[i, 2] = a2; X[i, 3] = a3; X[i, 4] = a4
@njit(cache=True)
def _lift_gd_vd(x, p, c):
    V, gam, th, Tc, Tr = x[0], x[1], x[2], x[3], x[4]; M = c[0]; G = c[1]; Vs = max(V, 1.0); al = th - gam
    L, D = _aero(Vs, al, p, c); lift = L + Tc * np.sin(al) + Tr * np.cos(al)
    gd = (lift - M * G * np.cos(gam)) / (M * Vs); vd = (Tc * np.cos(al) - D - Tr * np.sin(al) - M * G * np.sin(gam)) / M
    return lift, gd, vd
@njit(cache=True)
def _cons_min(x, p, c, marg):
    V, gam, th = x[0], x[1], x[2]; M = c[0]; G = c[1]; al = th - gam
    lift, gd, vd = _lift_gd_vd(x, p, c)
    v = lift / (M * G * np.cos(gam)) - (1 - c[27]) - marg[0]
    v = min(v, c[28] - al - marg[1]); v = min(v, c[29] - th - marg[2]); v = min(v, th - c[30] - marg[3])
    v = min(v, c[31] - gam - marg[4]); v = min(v, gam - c[32] - marg[5]); v = min(v, gd + c[33] - marg[6]); v = min(v, V - c[34] - marg[7])
    return v
@njit(cache=True)
def _term_min(x, p, c):
    V, gam, th = x[0], x[1], x[2]; M = c[0]; G = c[1]; al = th - gam
    lift, gd, vd = _lift_gd_vd(x, p, c); lf = lift / (M * G * np.cos(gam))
    v = lf - c[35]; v = min(v, c[36] - lf); v = min(v, c[37] - abs(gam)); v = min(v, c[38] - abs(gd)); v = min(v, al - c[39]); v = min(v, c[40] - al)
    v = min(v, V - c[41]); v = min(v, c[42] - V); v = min(v, c[43] - abs(vd))
    return v
@njit(cache=True)
def _backup(x, up, gd, vd, c, VT, AT, out):
    V, gam, th = x[0], x[1], x[2]
    r = min(max(-c[8] * gam, c[9]), c[10])
    ar = min(max(np.interp(V, VT, AT), c[12]), c[13])
    thsp = gam + c[11] * min(r, 0.0) + ar
    thsp = min(max(thsp, up[0] - c[14]), up[0] + c[14]); thsp = min(max(thsp, c[17]), c[18])
    trc = up[2] + min(max(c[21] * (r - gd), -c[16]), c[16]); trc = min(max(trc, 0.0), c[19])
    a_ref = min(max(c[22] * (min(max(V, c[25]), c[26]) - V), -c[23]), c[23])
    tcc = up[1] + min(max(c[24] * (a_ref - vd), -c[15]), c[15]); tcc = min(max(tcc, 0.0), c[20])
    out[0] = thsp; out[1] = tcc; out[2] = trc
@njit(cache=True)
def certify(x, u, Parr, gust, H, sub, marg, c, VT, AT):
    """returns (certified, smallest margin); same semantics as bsf.Filter.check"""
    n = Parr.shape[0]; X = np.empty((n, 5)); U = np.empty((n, 3)); ub = np.empty(3)
    margin = 1e9
    for i in range(n):
        for j in range(5): X[i, j] = x[j]
        _step_into(X, i, u[0], u[1], u[2], Parr[i], gust[i], sub, c); U[i, 0] = u[0]; U[i, 1] = u[1]; U[i, 2] = u[2]; margin = min(margin, _cons_min(X[i], Parr[i], c, marg))
    for k in range(H):
        if margin < 0: return False, margin
        tm = 1e9
        for i in range(n): tm = min(tm, _term_min(X[i], Parr[i], c))
        if tm >= 0: return True, min(margin, tm)
        for i in range(n):
            lift, gd, vd = _lift_gd_vd(X[i], Parr[i], c)
            _backup(X[i], U[i], gd, vd, c, VT, AT, ub)
            _step_into(X, i, ub[0], ub[1], ub[2], Parr[i], gust[i], sub, c); U[i, 0] = ub[0]; U[i, 1] = ub[1]; U[i, 2] = ub[2]
            margin = min(margin, _cons_min(X[i], Parr[i], c, marg))
    tm = 1e9
    for i in range(n): tm = min(tm, _term_min(X[i], Parr[i], c))
    return (margin >= 0) and (tm >= 0), min(margin, tm)
@njit(cache=True, parallel=True)
def certify_par(x, u, Parr, gust, H, sub, marg, c, VT, AT):
    """same decisions as certify; plants are processed in parallel threads, one synchronisation per step"""
    n = Parr.shape[0]; X = np.empty((n, 5)); U = np.empty((n, 3)); mg = np.empty(n); tmv = np.empty(n)
    for i in prange(n):
        for j in range(5): X[i, j] = x[j]
        _step_into(X, i, u[0], u[1], u[2], Parr[i], gust[i], sub, c); U[i, 0] = u[0]; U[i, 1] = u[1]; U[i, 2] = u[2]; mg[i] = _cons_min(X[i], Parr[i], c, marg)
    margin = 1e9
    for i in range(n): margin = min(margin, mg[i])
    for k in range(H):
        if margin < 0: return False, margin
        for i in prange(n):
            tmv[i] = _term_min(X[i], Parr[i], c)
            ub = np.empty(3); lift, gd, vd = _lift_gd_vd(X[i], Parr[i], c)
            _backup(X[i], U[i], gd, vd, c, VT, AT, ub)
            _step_into(X, i, ub[0], ub[1], ub[2], Parr[i], gust[i], sub, c); U[i, 0] = ub[0]; U[i, 1] = ub[1]; U[i, 2] = ub[2]
            mg[i] = _cons_min(X[i], Parr[i], c, marg)
        tm = 1e9
        for i in range(n): tm = min(tm, tmv[i])
        if tm >= 0: return True, min(margin, tm)
        for i in range(n): margin = min(margin, mg[i])
    tm = 1e9
    for i in range(n): tm = min(tm, _term_min(X[i], Parr[i], c))
    return (margin >= 0) and (tm >= 0), min(margin, tm)
THREADS = 1
def check(F, x, u_prev, u):
    """drop-in replacement for bsf.Filter.check (uses F.P, F.H); THREADS > 1 uses the parallel version"""
    key = F.alive.tobytes()
    if getattr(F, "_pk_key", None) != key:
        F._pk = pack(F.P); F._pk_key = key; F._gust = np.zeros(len(F._pk)) if getattr(F, "gust_rollout", 0.0) == 0.0 else np.resize(np.array([F.gust_rollout, -F.gust_rollout]), len(F._pk))
    if THREADS > 1:
        set_num_threads(THREADS); return certify_par(np.asarray(x, float), np.asarray(u, float), F._pk, F._gust, F.H, bsf.SUB, bsf.MARGIN, CONST, VT, AT)
    return certify(np.asarray(x, float), np.asarray(u, float), F._pk, F._gust, F.H, bsf.SUB, bsf.MARGIN, CONST, VT, AT)
