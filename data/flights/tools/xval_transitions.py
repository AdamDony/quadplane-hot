"""Cross-validation of the plant family on the transitions of every flight: the point-mass model (wing polar, pusher and rotor
lags) is driven by the recorded pitch and throttles from the recorded initial state, and the simulated airspeed and flight path
are compared with the flight. Three parameter choices: (a) the nominal model of the article, with the rotor map calibrated
from the hover throttle of the configuration; (b) the best plant inside the identified box; (c) the best plant without bounds."""
import os, sys, json, numpy as np
from scipy.optimize import least_squares
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IDENT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'code', 'ident.json'))); A = IDENT['aero']
G, RHO, M, S = 9.81, 1.225, 8.0, 2.0 * 0.292
NOM = dict(CL0=A['CL0'], CLa=A['CLa'], CD0=A['CD0'], k=A['k'], beta_c=1.0, beta_r=1.0)
BOX = dict(CL0=(A['CL0'] - 2 * A['CL0_std'], A['CL0'] + 2 * A['CL0_std']), CLa=(0.75 * A['CLa'], 1.25 * A['CLa']), CD0=(A['CD0'] - 0.044, A['CD0'] + 0.044), k=(0.75 * A['k'], 1.25 * A['k']),
           beta_c=(1 - 2 * 3.3 / A['k_c'], 1 + 2 * 3.3 / A['k_c']), beta_r=(0.85, 1.15))
KEYS = list(NOM.keys())
R = {r['session']: r for r in json.load(open(os.path.join(ROOT, 'ident', 'flights.json')))}
cfg = lambda s: 'A' if s in ('sess006', 'sess009', 'sess021', 'sess023') else 'B'          # Sep-Nov propulsion vs Dec propulsion (hover throttle 0.69 vs 0.44)
rot_h = {c: np.mean([R[s]['rot_hover'] for s in R if cfg(s) == c and R[s].get('rot_hover') and R[s]['hover_s'] > 20]) for c in 'AB'}
k_r = {c: M * G / rot_h[c] for c in 'AB'}
HZ = 2.0   # prediction horizon [s] of the multi-step validation: each window is re-initialised from the recorded state
def simulate(p, d, kr):
    """multi-step prediction: windows of HZ seconds started every second, each from the recorded airspeed and flight path,
    with the thrust states of the actuator lags driven by the recorded commands from the start of the record"""
    t, th, tp, rot = d['t'], d['th'], d['tp'], d['rot']; n = len(t); ac = np.exp(-0.02 / 0.5); ar = np.exp(-0.02 / 0.15)
    Tc = np.empty(n); Tr = np.empty(n); Tc[0] = A['k_c'] * p['beta_c'] * tp[0]; Tr[0] = kr * p['beta_r'] * rot[0]
    for i in range(1, n): Tc[i] = ac * Tc[i - 1] + (1 - ac) * A['k_c'] * p['beta_c'] * tp[i - 1]; Tr[i] = ar * Tr[i - 1] + (1 - ar) * kr * p['beta_r'] * rot[i - 1]
    w = int(HZ / 0.02); Vp = []; gp = []; Vm = []; gm = []
    for s0 in range(0, n - w, 50):
        if d['V'][s0] < 3.0: continue                                            # hover without forward speed carries no wing information
        V, gam = d['V'][s0], d['gam'][s0]
        for i in range(s0 + 1, s0 + w):
            al = th[i - 1] - gam; Vs = max(V, 1.0); qb = 0.5 * RHO * Vs ** 2; CL = p['CL0'] + p['CLa'] * np.clip(al, np.radians(-14), np.radians(10)); D = qb * S * (p['CD0'] + p['k'] * CL ** 2)
            dV = (Tc[i - 1] * np.cos(al) - D - Tr[i - 1] * np.sin(al) - M * G * np.sin(gam)) / M; dg = (qb * S * CL + Tc[i - 1] * np.sin(al) + Tr[i - 1] * np.cos(al) - M * G * np.cos(gam)) / (M * Vs)
            V = V + 0.02 * dV; gam = gam + 0.02 * dg; Vp.append(V); gp.append(gam); Vm.append(d['V'][i]); gm.append(d['gam'][i])
    return np.array(Vp), np.array(gp), np.array(Vm), np.array(gm)
def windows(s):
    z = np.load(os.path.join(ROOT, 'ident', s + '_sig.npz')); t = z['t']; out = []
    tp = np.clip((z['pusher'] - 1000.0) / 1000.0, 0, 1)
    for kind, key in (('front', 'front_t'), ('back', 'back_t')):
        for ts in R[s][key]:
            m = (t >= ts - 1.0) & (t <= ts + 12.0)
            if m.sum() < 300 or z['V'][m].max() < 8: continue
            out.append((kind, ts, dict(t=t[m], V=z['V'][m], gam=z['gam'][m], th=z['th'][m], tp=tp[m], rot=z['rot'][m])))
    return out
def err(Vp, gp, Vm, gm): return np.sqrt(np.mean((Vp - Vm) ** 2)), np.degrees(np.sqrt(np.mean((gp - gm) ** 2)))
def fit(d, kr, bounded):
    lo = [BOX[k][0] for k in KEYS] if bounded else [0.3, 1.0, 0.0, 0.0, 0.3, 0.3]; hi = [BOX[k][1] for k in KEYS] if bounded else [2.0, 7.0, 0.6, 0.3, 2.0, 2.0]
    def res(x):
        p = dict(zip(KEYS, x)); Vp, gp, Vm, gm = simulate(p, d, kr); return np.concatenate([Vp - Vm, (gp - gm) * 10.0])
    x0 = np.clip([NOM[k] for k in KEYS], lo, hi); sol = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=200); return dict(zip(KEYS, sol.x))
if __name__ == '__main__':
    rows = []
    for s in sorted(R):
        for kind, ts, d in windows(s):
            kr = k_r[cfg(s)]; e_nom = err(*simulate(NOM, d, kr)); pb = fit(d, kr, True); e_box = err(*simulate(pb, d, kr)); pf = fit(d, kr, False); e_free = err(*simulate(pf, d, kr))
            rows.append(dict(session=s, config=cfg(s), kind=kind, t=float(ts), v_rmse_nom=float(e_nom[0]), g_rmse_nom=float(e_nom[1]), v_rmse_box=float(e_box[0]), g_rmse_box=float(e_box[1]), v_rmse_free=float(e_free[0]), g_rmse_free=float(e_free[1]),
                             p_box={k: float(v) for k, v in pb.items()}, p_free={k: float(v) for k, v in pf.items()}, at_bound=[k for k in KEYS if min(abs(pb[k] - BOX[k][0]), abs(pb[k] - BOX[k][1])) < 1e-3 * (BOX[k][1] - BOX[k][0])]))
            r = rows[-1]; print('%s %s %-5s t=%7.1f | V rmse nominal %.2f box %.2f free %.2f m/s | gamma rmse %.1f %.1f %.1f deg | at box bound: %s' % (s, r['config'], kind, ts, r['v_rmse_nom'], r['v_rmse_box'], r['v_rmse_free'], r['g_rmse_nom'], r['g_rmse_box'], r['g_rmse_free'], r['at_bound']), flush=True)
    json.dump(dict(k_r=k_r, rot_hover=rot_h, rows=rows), open(os.path.join(ROOT, 'ident', 'xval.json'), 'w'), indent=1)
