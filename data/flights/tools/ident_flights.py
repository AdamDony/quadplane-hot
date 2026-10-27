"""Re-identification of the longitudinal model on every flight with transitions, with the procedure of the article:
constant-wind fit, lift balance for C_L0 (C_La and k from the CFD chain), equation-error fit of the airspeed equation for
C_D0 and the pusher gain, output-error fit of the attitude loop, hover calibration of the rotor map; then cross-validation
of the nominal model of the article on the transitions of the other flights."""
import sys, os, json, numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.integrate import solve_ivp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px4log
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDENT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'code', 'ident.json'))); A = IDENT['aero']
G, RHO, M, S = 9.81, 1.225, 8.0, 2.0 * 0.292; CLa, kind = A['CLa'], A['k']
FLIGHTS = ['sess006', 'sess009', 'sess021', 'sess023', 'sess079', 'sess088', 'sess095', 'sess098', 'sess102', 'sess115', 'sess127', 'sess129', 'sess136', 'sess139', 'sess144']
KEEP = {'ATT', 'ATSP', 'LPOS', 'AIRS', 'OUT0', 'OUT1', 'VTOL', 'BATT', 'STAT', 'GPS'}
def segments(mask, t, min_len):
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]: j += 1
            if t[j] - t[i] >= min_len: out.append((t[i], t[j]))
            i = j + 1
        else: i += 1
    return out
def one(sess):
    L = px4log.read(os.path.join(ROOT, 'raw', sess, 'log001.px4log'), KEEP); r = dict(session=sess)
    v = L['VTOL']; tv = v['t']; rw = np.array(v['RwMode']); tr = np.array(v['TransMode'])
    fronts = [tv[i + 1] for i in range(len(tr) - 1) if tr[i] < 0.5 and tr[i + 1] > 0.5 and rw[i + 1] > 0.5]      # transition mode entered from multicopter mode
    fronts = [ts for ts in fronts if np.any((tv > ts) & (tv < ts + 15) & (rw < 0.5))]                               # completed: fixed-wing mode reached
    backs = [tv[i + 1] for i in range(len(rw) - 1) if rw[i] < 0.5 and rw[i + 1] > 0.5]
    r['front_t'] = [float(x) for x in fronts]; r['back_t'] = [float(x) for x in backs]
    t0, t1 = max(L['LPOS']['t'][0], L['ATT']['t'][0]) + 1, min(L['LPOS']['t'][-1], L['ATT']['t'][-1]) - 1; tg = np.arange(t0, t1, 0.02)
    I = lambda name, col: np.interp(tg, L[name]['t'], np.array(L[name][col], float))
    mot = np.stack([I('OUT0', 'Out%d' % k) for k in range(4)], 1); rotors_on = mot.max(1) > 1200; rot = np.clip((mot.mean(1) - 1150.0) / 850.0, 0, 1)
    rwg = np.interp(tg, tv, rw) > 0.5; trg = np.interp(tg, tv, tr) > 0.5; air = I('AIRS', 'TrueSpeed')
    landed = np.interp(tg, L['STAT']['t'], np.array(L['STAT']['Landed'], float)) > 0.5
    cruise = (~rwg) & (~trg) & (~rotors_on) & (air > 9.0) & (~landed)
    segs = [(a + 3.0, b) for a, b in segments(cruise, tg, 15.0)]; mc = np.zeros_like(cruise)
    for a, b in segs: mc |= (tg >= a) & (tg <= b)
    r['cruise_s'] = float(mc.sum() * 0.02)
    vn, ve, vd = I('LPOS', 'VX'), I('LPOS', 'VY'), I('LPOS', 'VZ')
    m1 = mc & (np.r_[True, np.diff(np.searchsorted(L['AIRS']['t'], tg)) > 0])                                     # one sample per airspeed message
    def res(p): return np.sqrt((vn[m1] - p[0]) ** 2 + (ve[m1] - p[1]) ** 2 + vd[m1] ** 2) - air[m1]
    w = least_squares(res, [0.0, 0.0]).x if m1.sum() > 10 else np.zeros(2); r['wind'] = w.tolist(); r['wind_rms'] = float(np.sqrt(np.mean(res(w) ** 2))) if m1.sum() > 10 else None
    vna, vea = vn - w[0], ve - w[1]; V = savgol_filter(np.sqrt(vna ** 2 + vea ** 2 + vd ** 2), 25, 3); gam = savgol_filter(np.arctan2(-vd, np.hypot(vna, vea)), 25, 3)
    gdot = savgol_filter(np.arctan2(-vd, np.hypot(vna, vea)), 25, 3, deriv=1, delta=0.02); Vdot = savgol_filter(np.sqrt(vna ** 2 + vea ** 2 + vd ** 2), 51, 3, deriv=1, delta=0.02)
    th = I('ATT', 'Pitch'); phi = I('ATT', 'Roll'); thsp = I('ATSP', 'PitchSP'); tsp = I('ATSP', 'ThrustSP'); al = th - gam; qb = 0.5 * RHO * V ** 2
    # roll during transitions (front: 2 s before mode switch to 10 s after; back: 10 s from the switch)
    rmask = np.zeros_like(mc)
    for ts in fronts: rmask |= (tg >= ts - 2) & (tg <= ts + 10)
    for ts in backs: rmask |= (tg >= ts) & (tg <= ts + 10)
    r['roll_trans_max_deg'] = float(np.degrees(np.abs(phi[rmask]).max())) if rmask.any() else None; r['roll_trans_rms_deg'] = float(np.degrees(np.sqrt(np.mean(phi[rmask] ** 2)))) if rmask.any() else None
    if mc.sum() > 500:
        k_c = 25.0
        for it in range(4):
            Tc = k_c * tsp; CLreq = (M * V * gdot + M * G * np.cos(gam) - Tc * np.sin(al)) / (np.cos(phi) * qb * S)
            CL0 = float(np.mean(CLreq[mc] - CLa * al[mc])); CLm = CL0 + CLa * al
            X = np.column_stack([tsp[mc] * np.cos(al[mc]), -qb[mc] * S]); y = (M * Vdot + M * G * np.sin(gam) + qb * S * kind * CLm ** 2)[mc]
            b = np.linalg.lstsq(X, y, rcond=None)[0]; k_c, CD0 = float(b[0]), float(b[1])
        # with the pusher gain of the article fixed (thrust and parasite drag are not separable from a cruise at near-constant airspeed)
        kc0 = A['k_c']; Tc = kc0 * tsp; CLreq0 = (M * V * gdot + M * G * np.cos(gam) - Tc * np.sin(al)) / (np.cos(phi) * qb * S); CL0f = float(np.mean(CLreq0[mc] - CLa * al[mc])); CLmf = CL0f + CLa * al
        CD0_fix = float(np.mean(((kc0 * tsp * np.cos(al) - M * Vdot - M * G * np.sin(gam)) / (qb * S) - kind * CLmf ** 2)[mc]))
        wins = [(a0, a0 + 20.0) for a0 in np.arange(tg[mc][0], tg[mc][-1], 20.0)]; wcl = [np.mean((CLreq0 - CLa * al)[mc & (tg >= a0) & (tg < a1)]) for a0, a1 in wins if (mc & (tg >= a0) & (tg < a1)).sum() > 300]
        wcd = [np.mean(((kc0 * tsp * np.cos(al) - M * Vdot - M * G * np.sin(gam)) / (qb * S) - kind * CLmf ** 2)[mc & (tg >= a0) & (tg < a1)]) for a0, a1 in wins if (mc & (tg >= a0) & (tg < a1)).sum() > 300]
        r.update(CL0_kcfix=CL0f, CD0_kcfix=CD0_fix, CL0_win_std=float(np.std(wcl)) if len(wcl) > 1 else None, CD0_win_std=float(np.std(wcd)) if len(wcd) > 1 else None, n_win=len(wcl))
        e = y - X @ b; r.update(CL0=CL0, CD0=CD0, k_c=k_c, CL_cruise=float(np.mean(CLreq[mc])), alpha_cruise_deg=float(np.degrees(al[mc].mean())), V_cruise=float(V[mc].mean()), tsp_cruise=float(tsp[mc].mean()), r2_drag=float(1 - e.var() / y.var()))
        # attitude loop: output error on 20 s windows of the cruise
        def fit_tau(idx, win=20.0):
            ti = np.where(idx)[0]; n = int(win / 0.02); starts = [ti[j] for j in range(0, len(ti) - n, n) if ti[j + n - 1] - ti[j] == n - 1]
            if not starts: return None
            def sim(p, s):
                x = np.empty(n); x[0] = th[s]
                for i in range(1, n): x[i] = x[i - 1] + 0.02 * ((thsp[s + i - 1] - x[i - 1]) / p[0] + p[1])
                return x
            sol = least_squares(lambda p: np.concatenate([sim(p, s) - th[s:s + n] for s in starts]), [0.5, 0.0], bounds=([0.05, -1], [5, 1]))
            rr = sol.fun; tt = np.concatenate([th[s:s + n] for s in starts]); return dict(tau=float(sol.x[0]), r2=float(1 - rr.var() / tt.var()), windows=len(starts))
        r['att_cruise'] = fit_tau(mc)
    # attitude loop around the transitions, where the pitch setpoint moves (windows of 4.5 s)
    def fit_tau_win(idx, win=4.5):
        ti = np.where(idx)[0]; n = int(win / 0.02); starts = [ti[j] for j in range(0, len(ti) - n, n) if ti[j + n - 1] - ti[j] == n - 1]
        out = []
        for s0 in starts:
            if np.degrees(np.std(thsp[s0:s0 + n])) < 1.0: continue           # too little excitation in this window
            def sim(p):
                x = np.empty(n); x[0] = th[s0]
                for i in range(1, n): x[i] = x[i - 1] + 0.02 * ((thsp[s0 + i - 1] - x[i - 1]) / p[0] + p[1])
                return x
            sol = least_squares(lambda p: sim(p) - th[s0:s0 + n], [0.5, 0.0], bounds=([0.05, -1], [5, 1])); rr = sol.fun; r2 = 1 - rr.var() / th[s0:s0 + n].var()
            if r2 > 0.5: out.append(float(sol.x[0]))
        return out
    tmask = np.zeros_like(mc)
    for ts in fronts: tmask |= (tg >= ts - 4) & (tg <= ts + 10)
    for ts in backs: tmask |= (tg >= ts - 2) & (tg <= ts + 12)
    r['tau_trans'] = fit_tau_win(tmask)
    # roll angle during the hand-off itself (transition flag set)
    hm = trg & (~landed)
    r['roll_handoff_max_deg'] = float(np.degrees(np.abs(phi[hm]).max())) if hm.any() else None; r['roll_handoff_rms_deg'] = float(np.degrees(np.sqrt(np.mean(phi[hm] ** 2)))) if hm.any() else None; r['handoff_s'] = float(hm.sum() * 0.02)
    hov = rwg & (~trg) & (~landed) & (np.hypot(vn, ve) < 1.0) & (-I('LPOS', 'Z') > 5) & rotors_on
    r['hover_s'] = float(hov.sum() * 0.02)
    if hov.sum() > 100:
        r['rot_hover'] = float(rot[hov].mean()); r['k_r_8kg'] = float(M * G / r['rot_hover']); r['v_hover'] = float(np.mean(np.interp(tg[hov], L['BATT']['t'], L['BATT']['VFilt'])))
    r['v_cruise'] = float(np.mean(np.interp(tg[mc], L['BATT']['t'], L['BATT']['VFilt']))) if mc.any() else None
    # signals for the cross-validation of the transitions
    np.savez(os.path.join(ROOT, 'ident', sess + '_sig.npz'), t=tg, V=V, gam=gam, th=th, thsp=thsp, tsp=tsp, rot=rot, rwg=rwg, trg=trg, mc=mc, pusher=I('OUT1', 'Out4'))
    return r
if __name__ == '__main__':
    with Pool(4) as pool: rows = pool.map(one, FLIGHTS)
    json.dump(rows, open(os.path.join(ROOT, 'ident', 'flights.json'), 'w'), indent=1)
    for r in rows:
        tt = r.get('tau_trans') or []
        print('%s cruise %4.0f s (%d win) | CL0 %s (std %s) CD0|kc %s (std %s) | tau trans n=%d median %s | rot_hover %s V %s | roll hand-off max %s rms %s over %s s' % (r['session'], r['cruise_s'], r.get('n_win', 0), round(r.get('CL0_kcfix', np.nan), 3), None if r.get('CL0_win_std') is None else round(r['CL0_win_std'], 3), round(r.get('CD0_kcfix', np.nan), 3), None if r.get('CD0_win_std') is None else round(r['CD0_win_std'], 3), len(tt), round(float(np.median(tt)), 2) if tt else None, round(r.get('rot_hover', np.nan), 3), round(r.get('v_hover', np.nan), 2), None if r['roll_handoff_max_deg'] is None else round(r['roll_handoff_max_deg'], 1), None if r['roll_handoff_rms_deg'] is None else round(r['roll_handoff_rms_deg'], 1), round(r['handoff_s'], 1)))
