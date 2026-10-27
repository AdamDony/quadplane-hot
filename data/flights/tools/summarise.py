"""One row per session: date, durations, armed and airborne time, altitude, airspeed, VTOL mode changes, battery, parameters."""
import sys, os, json, glob, numpy as np, datetime as dt
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px4log
KEEP = {'TIME', 'STAT', 'VTOL', 'AIRS', 'GPS', 'LPOS', 'BATT', 'ATT', 'PARM', 'VER', 'OUT0', 'OUT1', 'ARSP'}
def edges(x):
    x = np.asarray(x); return int(np.sum((x[1:] > 0.5) & (x[:-1] < 0.5))), int(np.sum((x[1:] < 0.5) & (x[:-1] > 0.5)))
def one(path):
    s = os.path.basename(os.path.dirname(path)); r = dict(session=s, mb=round(os.path.getsize(path) / 1e6, 2))
    try: L = px4log.read(path, KEEP)
    except Exception as e: r['error'] = repr(e); return r
    t = L.get('TIME', {}).get('t', np.array([np.nan])); r['span_min'] = round(float((np.nanmax(t) - np.nanmin(t)) / 60), 2) if len(t) > 1 else 0; r['resync'] = L['_meta']['resync']
    g = L.get('GPS')
    if g is not None:
        gt = np.array(g['GPSTime']); ok = gt > 1.5e15
        if ok.any(): r['utc_start'] = dt.datetime.utcfromtimestamp(gt[ok][0] * 1e-6).strftime('%Y-%m-%d %H:%M'); r['lat'] = round(float(np.median(np.array(g['Lat'])[ok])), 4); r['lon'] = round(float(np.median(np.array(g['Lon'])[ok])), 4)
        r['gps_fix_max'] = int(np.max(g['Fix'])) if len(g['Fix']) else 0
    st = L.get('STAT')
    if st is not None and len(st['t']) > 1:
        arm = np.array(st['ArmS']) >= 2; landed = np.array(st['Landed']) > 0.5; dts = np.diff(st['t'], append=st['t'][-1])
        r['armed_min'] = round(float(np.sum(dts[arm]) / 60), 2); r['airborne_min'] = round(float(np.sum(dts[arm & ~landed]) / 60), 2)
    v = L.get('VTOL')
    if v is not None and len(v['t']) > 1:
        rw = np.array(v['RwMode']); tr = np.array(v['TransMode']); r['to_fw'], r['to_rw'] = edges(1 - rw)[0], edges(1 - rw)[1]; r['trans_events'] = edges(tr)[0]
        dts = np.diff(v['t'], append=v['t'][-1]); r['fw_min'] = round(float(np.sum(dts[rw < 0.5]) / 60), 2)
    a = L.get('AIRS')
    if a is not None and len(a['t']): ias = np.array(a['IndSpeed']); r['ias_p95'] = round(float(np.percentile(ias, 95)), 1); r['ias_max'] = round(float(ias.max()), 1)
    lp = L.get('LPOS')
    if lp is not None and len(lp['t']): z = -np.array(lp['Z']); r['alt_max'] = round(float(z.max() - np.percentile(z, 2)), 1); r['dist_max'] = round(float(np.max(np.hypot(lp['X'], lp['Y']))), 0)
    b = L.get('BATT')
    if b is not None and len(b['t']): vf = np.array(b['VFilt']); vf = vf[vf > 5]; r['v_start'] = round(float(vf[:5].mean()), 2) if len(vf) else None; r['v_end'] = round(float(vf[-5:].mean()), 2) if len(vf) else None; r['mah'] = round(float(np.max(b['Discharged'])), 0)
    p = L.get('PARM')
    if p is not None:
        P = dict(zip(p['Name'], p['Value'])); r['params'] = {k: round(float(P[k]), 4) for k in ('VT_ARSP_TRANS', 'VT_ARSP_BLEND', 'MPC_THR_HOVER', 'VT_TYPE', 'FW_AIRSPD_TRIM', 'FW_AIRSPD_MIN', 'VT_F_TRANS_DUR', 'VT_B_TRANS_DUR', 'FW_PSP_OFF', 'VT_FW_PERM_STAB', 'BAT_N_CELLS', 'BAT_CAPACITY', 'SYS_AUTOSTART') if k in P}
    ver = L.get('VER')
    if ver is not None: r['fw'] = ver.get('FwGit', [''])[0][:10] if 'FwGit' in ver else ''
    return r
if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(sys.argv[1], 'sess*/log*.px4log')))
    with Pool(6) as pool: rows = pool.map(one, files)
    json.dump(rows, open(sys.argv[2], 'w'), indent=1); print(len(rows), 'sessions summarised')
