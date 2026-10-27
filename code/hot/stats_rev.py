"""Statistics of the revision: survival curves of the time to target with censoring at the 20 s horizon (Kaplan-Meier; with a
common administrative horizon the estimator equals the empirical fraction reached by time t), log-rank tests against HOT, Wilson
intervals of the success rates, paired Wilcoxon tests with censored times ranked last, the factorial table (architecture x
training x module), the out-of-box curves and the zero-failure bounds."""
import os, sys, json, glob, numpy as np
from scipy.stats import chi2, wilcoxon, norm
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "..", "..", "results"); FD = os.path.join(H, "..", "..", "figdata"); DES = os.path.join(H, "..", "..", "design")
HOR = 20.0
def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "*.json"))):
        if os.path.basename(f).startswith("old_"): continue
        try: d = json.load(open(f))
        except Exception: continue
        if isinstance(d, list): rows += [x for x in d if isinstance(x, dict) and "ctrl" in x and "cell" in x]
    # one row per (ctrl, cell, rho0, plant, seed): later files (revision) win over the submission campaign
    out = {}
    for r in rows: out[(r["ctrl"], r["cell"], r["rho0"], r.get("plant_id", -1), r.get("seed", 0))] = r
    return list(out.values())
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den; return (p, max(0.0, c - h), min(1.0, c + h))
def times(rr): return np.array([r["t_target"] if r["reached"] else np.inf for r in rr])
def km_curve(t, grid):
    return np.array([np.mean(t <= g) for g in grid])
def km_median(t):
    s = np.sort(t); n = len(s); k = int(np.ceil(0.5 * n)) - 1; return s[k] if np.isfinite(s[k]) else np.nan
def logrank(t1, t2):
    """two-sample log-rank test with censoring at the horizon (inf = censored)"""
    ev = np.unique(np.concatenate([t1[np.isfinite(t1)], t2[np.isfinite(t2)]])); O1 = E1 = Vv = 0.0
    for tt in ev:
        n1 = np.sum(t1 >= tt); n2 = np.sum(t2 >= tt); d1 = np.sum(t1 == tt); d2 = np.sum(t2 == tt); n = n1 + n2; d = d1 + d2
        if n < 2: continue
        O1 += d1; E1 += d * n1 / n; Vv += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if Vv <= 0: return np.nan, np.nan
    z = (O1 - E1) / np.sqrt(Vv); return float(z), float(1 - chi2.cdf(z * z, 1))
def paired(ra, rb, key="t_target", rho0=None):
    """paired Wilcoxon signed-rank test on matched (cell, rho0, plant, seed); a censored time is set to HOR + 1 = 21 s, so it counts
    as slower than every completed time and a pair with both times censored has no difference and drops out. With rho0 given,
    only that transition is used, so that every pair comes from a different plant."""
    if rho0 is not None: ra = [r for r in ra if r["rho0"] == rho0]; rb = [r for r in rb if r["rho0"] == rho0]
    ka = {(r["cell"], r["rho0"], r.get("plant_id", -1), r.get("seed", 0)): r for r in ra}; kb = {(r["cell"], r["rho0"], r.get("plant_id", -1), r.get("seed", 0)): r for r in rb}
    common = sorted(set(ka) & set(kb))
    if len(common) < 5: return dict(n=len(common), p=np.nan)
    a = np.array([ka[c][key] if ka[c]["reached"] else HOR + 1 for c in common]); b = np.array([kb[c][key] if kb[c]["reached"] else HOR + 1 for c in common])
    if np.all(a == b): return dict(n=len(common), p=1.0, med_diff=0.0)
    p = wilcoxon(a, b, zero_method="wilcox").pvalue; return dict(n=len(common), p=float(p), med_diff=float(np.median(b - a)), hot_better=bool(np.median(b - a) > 0 or (np.median(b - a) == 0 and np.mean(b - a) > 0)))
def mcnemar(ra, rb):
    """exact McNemar test on success within the window over matched transitions: n10 = HOT reached and the other did not, n01 = the reverse"""
    from scipy.stats import binomtest
    ka = {(r["cell"], r["rho0"], r.get("plant_id", -1), r.get("seed", 0)): bool(r["reached"]) for r in ra}; kb = {(r["cell"], r["rho0"], r.get("plant_id", -1), r.get("seed", 0)): bool(r["reached"]) for r in rb}
    common = set(ka) & set(kb); n10 = sum(ka[c] and not kb[c] for c in common); n01 = sum(kb[c] and not ka[c] for c in common)
    p = 1.0 if n10 + n01 == 0 else float(binomtest(n10, n10 + n01, 0.5).pvalue); return dict(n=len(common), hot_only=n10, other_only=n01, p=p)
def summary(rr):
    t = times(rr); k = int(np.sum(np.isfinite(t))); n = len(t); p, lo, hi = wilson(k, n)
    out = dict(n=n, reached=k, rate=p, ci=[lo, hi], t_median=float(km_median(t)) if n else np.nan, viol_pct=float(np.mean([r["viol_pct"] for r in rr])) if n else np.nan,
               viol_runs=int(sum(r["viol_pct"] > 0 for r in rr)), lf_min=float(np.min([r["lf_min"] for r in rr])) if n else np.nan, energy=float(np.mean([r["energy_Wh"] for r in rr])) if n else np.nan)
    if rr and "interventions" in rr[0]: out["interv_pct"] = float(100 * np.mean([r["interventions"] / 400.0 for r in rr]))
    return out

LAB = dict(threshold="THR", schedule="SCH", gspid="GS-PID", mpc="MPC", hot_nofilter="HOT", hot="HOT", mlp="MLP", mlp_f="MLP", lstm="LSTM", lstm_f="LSTM", ppo="PPO", ppo_f="PPO", sac="SAC", sac_f="SAC")
GROUPS = [("classical controllers", ["threshold", "schedule", "gspid", "mpc"]),
          ("learned policies, bare", ["mlp", "lstm", "ppo", "sac", "hot_nofilter"]),
          ("learned policies with the lift-safety module", ["mlp_f", "lstm_f", "ppo_f", "sac_f", "hot"])]
def friedman(by, ctrls, cell="cross", rho0=None):
    """mean rank of the time to target over the transitions flown by every controller in ctrls (censored = horizon + 1, ties averaged)"""
    from scipy.stats import rankdata, friedmanchisquare
    keys = None; tab = {}
    for c in ctrls:
        d = {(r["rho0"], r.get("plant_id", -1), r.get("seed", 0)): (r["t_target"] if r["reached"] else HOR + 1) for r in by.get((c, cell), []) if rho0 is None or r["rho0"] == rho0}
        tab[c] = d; keys = set(d) if keys is None else keys & set(d)
    keys = sorted(keys or [])
    if not keys: return {}, 0, np.nan
    M = np.array([[tab[c][k] for c in ctrls] for k in keys]); R = np.array([rankdata(row) for row in M]).mean(0)
    try: p = float(friedmanchisquare(*M.T).pvalue)
    except Exception: p = np.nan
    return dict(zip(ctrls, R)), len(keys), p
def fmt_ci(d): return "%.2f {\\scriptsize[%.2f, %.2f]}" % (d["rate"], d["ci"][0], d["ci"][1])
def write_cross_table(S, by, path):
    ctrls = [c for _, cs in GROUPS for c in cs if c in S["cross"] and c != "mpc"]
    R, nF, pF = friedman(by, ctrls); _, nFf, pFf = friedman(by, ctrls, rho0=6.0); _, nFb, pFb = friedman(by, ctrls, rho0=15.0)
    S["friedman"] = dict(ranks=R, n=nF, p=pF, n_front=nFf, p_front=pFf, n_back=nFb, p_back=pFb)
    with open(path, "w") as g:
        g.write("\\begin{tabular}{llccccccc}\\toprule\n controller & module & reached [95\\% CI] & median $t$ [s] & W$_{\\mathrm f}$/W$_{\\mathrm b}$ & energy [Wh] & min $\\lf$ & viol.\\ [\\%] & rank\\\\\\midrule\n")
        for gname, cs in GROUPS:
            cs = [c for c in cs if c in S["cross"]]
            if not cs: continue
            g.write("\\multicolumn{9}{l}{\\emph{%s}}\\\\\n" % gname)
            for c in cs:
                a = S["cross"][c]["all"]; w = S["wilcoxon"].get(c) or {}
                def sym(x): return "?" if not x or x.get("p") != x.get("p") else ("$=$" if x["p"] >= 0.05 else ("$+$" if x.get("hot_better") else "$-$"))
                ws = "" if c == "hot" else sym(w.get("front")) + "/" + sym(w.get("back"))
                mod = "LSM" if c.endswith("_f") or c == "hot" else ("--" if c in ("threshold", "schedule", "gspid", "mpc") else "bare")
                name = "\\textbf{HOT}" if c == "hot" else LAB[c]
                tm = "%.1f" % a["t_median"] if a["t_median"] == a["t_median"] else "$>20$"
                rk = "%.2f" % R[c] if c in R else "--"
                g.write(" %s & %s & %s & %s & %s & %.2f & %.2f & %.2f & %s\\\\\n" % (name, mod, fmt_ci(a), tm, ws, a["energy"], a["lf_min"], a["viol_pct"], rk))
        g.write("\\bottomrule\\end{tabular}\n")
def write_factor_table(S, path):
    """architecture x training x module on the unseen plants: each learned policy bare and with the module"""
    rows = [("MLP", "model", "mlp", "mlp_f"), ("LSTM", "model", "lstm", "lstm_f"), ("transformer (HOT)", "model", "hot_nofilter", "hot"), ("transformer, \\SI{15}{s} horizon", "model", "hot15_nf", "hot15"), ("MLP (PPO)", "reward", "ppo", "ppo_f"), ("MLP (SAC)", "reward", "sac", "sac_f")]
    with open(path, "w") as g:
        g.write("\\begin{tabular}{llcccccc}\\toprule\n & & \\multicolumn{3}{c}{bare policy} & \\multicolumn{3}{c}{with the module}\\\\\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n architecture & training & reached & median $t$ [s] & viol.\\ [\\%] & reached & median $t$ [s] & interv.\\ [\\%]\\\\\\midrule\n")
        for arch, tr, b, f in rows:
            cells = []
            for c, last in ((b, "viol_pct"), (f, "interv_pct")):
                a = S["cross"].get(c, {}).get("all")
                if not a: cells += ["--", "--", "--"]; continue
                tm = "%.1f" % a["t_median"] if a["t_median"] == a["t_median"] else "$>20$"
                v = a.get(last); cells += ["%.2f" % a["rate"], tm, "%.2f" % v if v is not None else "--"]
            S["factorial"][arch] = dict(training=tr, bare=S["cross"].get(b, {}).get("all"), lsm=S["cross"].get(f, {}).get("all"))
            g.write(" %s & %s & %s\\\\\n" % (arch, tr, " & ".join(cells)))
        g.write("\\bottomrule\\end{tabular}\n")

if __name__ == "__main__":
    rows = load(); by = {}
    for r in rows: by.setdefault((r["ctrl"], r["cell"]), []).append(r)
    S = dict(cross={}, factorial={}, obx={}, scen={}, logrank={}, wilcoxon={})
    CROSS = ["threshold", "schedule", "gspid", "mpc", "hot_nofilter", "hot", "mlp", "mlp_f", "lstm", "lstm_f", "ppo", "ppo_f", "sac", "sac_f", "hot15_nf", "hot15"]
    grid = np.arange(0.0, HOR + 0.001, 0.1)
    with open(os.path.join(FD, "km_cross.dat"), "w") as fh:
        cols = [c for c in CROSS if (c, "cross") in by]; fh.write("t " + " ".join(f"{c}_{d}" for c in cols for d in ("front", "back")) + "\n")
        curves = {(c, d): km_curve(times([r for r in by[(c, "cross")] if r["rho0"] == (6.0 if d == "front" else 15.0)]), grid) for c in cols for d in ("front", "back")}
        for i, g in enumerate(grid): fh.write("%.1f " % g + " ".join("%.4f" % curves[(c, d)][i] for c in cols for d in ("front", "back")) + "\n")
    for c in CROSS:
        if (c, "cross") not in by: continue
        rr = by[(c, "cross")]; S["cross"][c] = dict(all=summary(rr), front=summary([r for r in rr if r["rho0"] == 6.0]), back=summary([r for r in rr if r["rho0"] == 15.0]))
        if c != "hot" and ("hot", "cross") in by:
            S["logrank"][c] = {d: logrank(times([r for r in by[("hot", "cross")] if r["rho0"] == rho]), times([r for r in rr if r["rho0"] == rho])) for d, rho in (("front", 6.0), ("back", 15.0))}
            S["wilcoxon"][c] = dict(all=paired(by[("hot", "cross")], rr), front=paired(by[("hot", "cross")], rr, rho0=6.0), back=paired(by[("hot", "cross")], rr, rho0=15.0))
            S.setdefault("mcnemar", {})[c] = {d: mcnemar([r for r in by[("hot", "cross")] if r["rho0"] == rho], [r for r in rr if r["rho0"] == rho]) for d, rho in (("front", 6.0), ("back", 15.0))}
    for scale in ("1.0", "1.25", "1.5", "1.75", "2.0"):
        for c in ["hot", "hot_nofilter", "mlp", "mlp_f", "lstm", "lstm_f", "gspid", "threshold", "sac", "ppo"]:
            if (c, "obx" + scale) in by: S["obx"].setdefault(c, {})[scale] = summary(by[(c, "obx" + scale)])
    with open(os.path.join(FD, "obx_curve.dat"), "w") as fh:
        cs = [c for c in S["obx"]]; fh.write("scale " + " ".join(f"{c}_rate {c}_lo {c}_hi {c}_viol" for c in cs) + "\n")
        for scale in ("1.0", "1.25", "1.5", "1.75", "2.0"):
            vals = []
            for c in cs:
                d = S["obx"][c].get(scale); vals += ["%.4f %.4f %.4f %.3f" % (d["rate"], d["ci"][0], d["ci"][1], d["viol_pct"]) if d else "nan nan nan nan"]
            fh.write(scale + " " + " ".join(vals) + "\n")
    # the bound uses only plants drawn after the controller was fixed, with seeds used by no other experiment (scen: 2026, scen2: 2027);
    # the cross plants served during development and are reported separately
    sc = by.get(("hot", "scen"), []) + by.get(("hot", "scen2"), []); N = len(sc)
    # one experiment per plant: both transitions on the plant, failed if either violates (Proposition prop:scen)
    plants = {}
    for r in sc: plants.setdefault((r["cell"], r.get("plant_id", -1)), []).append(r)
    full = {k: v for k, v in plants.items() if len(v) == 2}; npl = len(full); nviol_pl = sum(any(r["viol_pct"] > 0 for r in v) for v in full.values())
    sc = [r for v in full.values() for r in v]; N = len(sc)          # only plants flown in both transitions, as in Proposition prop:scen
    S["scen"] = dict(transitions=N, plants=npl, scen_only=sum(len(v) for k, v in full.items() if k[0] == "scen"), scen2=sum(len(v) for k, v in full.items() if k[0] == "scen2"), violating=int(sum(r["viol_pct"] > 0 for r in sc)), violating_plants=int(nviol_pl), beta=0.01, eps=float(1 - 0.01 ** (1 / npl)) if npl and nviol_pl == 0 else np.nan, reached=summary(sc))
    TB = os.path.join(H, "..", "..", "paper", "tables"); write_cross_table(S, by, os.path.join(TB, "cross_rev.tex")); write_factor_table(S, os.path.join(TB, "factor.tex"))
    st = json.load(open(os.path.join(DES, "settle_numbers.json"))); S["settle"] = dict(pairs=st["pairs"], failures=st["failures"], eps=float(1 - 0.01 ** (1 / st["pairs"])))
    json.dump(S, open(os.path.join(RES, "stats_rev.json"), "w"), indent=1, default=float)
    for c, d in S["cross"].items(): print("%-13s reached %3d/%3d %.2f [%.2f,%.2f] t_med %.1f viol %.2f%% runs %d interv %s" % (c, d["all"]["reached"], d["all"]["n"], d["all"]["rate"], d["all"]["ci"][0], d["all"]["ci"][1], d["all"]["t_median"], d["all"]["viol_pct"], d["all"]["viol_runs"], "%.1f%%" % d["all"]["interv_pct"] if "interv_pct" in d["all"] else "-"))
    print("logrank", {c: {d: (round(v[0], 2), round(v[1], 4)) for d, v in x.items()} for c, x in S["logrank"].items()})
    for c, v in S["wilcoxon"].items(): print("wilcoxon %-13s" % c, {d: (v[d]["n"], None if v[d]["p"] != v[d]["p"] else float("%.2g" % v[d]["p"]), v[d].get("hot_better")) for d in ("all", "front", "back")}, "mcnemar", {d: (m["hot_only"], m["other_only"], float("%.2g" % m["p"])) for d, m in S["mcnemar"].get(c, {}).items()})
    print("scen", S["scen"]); print("settle", S["settle"]); print("friedman", S.get("friedman"))
    for c, d in S["obx"].items(): print("obx", c, {s: (round(v["rate"], 2), round(v["viol_pct"], 2)) for s, v in d.items()})
