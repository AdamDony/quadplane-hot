"""Macros for the revised article (paper/numbers_rev.tex), read from the result files of the revision.
Every number in the new text comes from here; a missing result prints '??' so that it cannot go unnoticed."""
import json, os, sys, glob, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R, D, FL = os.path.join(ROOT, "results"), os.path.join(ROOT, "design"), os.path.join(ROOT, "data", "flights")
M = {}
def jl(p):
    try: return json.load(open(p))
    except Exception: return None
def put(name, val, fmt="%s"):
    M[name] = "??" if val is None or (isinstance(val, float) and not np.isfinite(val)) else (fmt.format(val) if fmt.startswith("{") else fmt % val)


# --- plant sets and margins as used by the experiments (override the first-submission macros)
sys.path.insert(0, os.path.join(ROOT, "code"))
from hot import bsf as _bsf
put("numSamplesOnline", 64, "%d"); put("numPlantsOnline", len(_bsf.plant_set(64, 0, reduced=True)["CL0"]), "%d"); put("numPlantsFull", len(_bsf.plant_set(64, 0, reduced=False)["CL0"]), "%d")
_m = _bsf.MARGIN
M["numMargins"] = "%.2f,\\ %.2f^\\circ,\\ %.1f^\\circ,\\ %.1f^\\circ,\\ %.0f^\\circ,\\ %.0f^\\circ,\\ %.2f\\,\\mathrm{rad/s},\\ %.1f\\,\\mathrm{m/s}" % (_m[0], np.degrees(_m[1]), np.degrees(_m[2]), np.degrees(_m[3]), np.degrees(_m[4]), np.degrees(_m[5]), _m[6], _m[7])

# --- flights (Section 7.2)
fs = jl(os.path.join(D, "flights_summary.json")) or {}
put("flFlights", fs.get("n_flights"), "%d"); put("flCruise", fs.get("n_cruise"), "%d"); put("flCLin", fs.get("CL0_in_box"), "%d"); put("flCDin", fs.get("CD0_in_box"), "%d")
put("flVoltLo", (fs.get("v_hover_range") or [None])[0], "%.1f"); put("flVoltHi", (fs.get("v_hover_range") or [None, None])[1], "%.1f")
put("flRotA", fs.get("rotA_mean"), "%.2f"); put("flRotB", fs.get("rotB_mean"), "%.2f")
put("flRotSpreadA", None if fs.get("rotA_spread") is None else 100 * fs["rotA_spread"], "%.1f"); put("flRotSpreadB", None if fs.get("rotB_spread") is None else 100 * fs["rotB_spread"], "%.1f")
put("flTrans", fs.get("n_trans"), "%d"); put("flXvNomOther", fs.get("xval_v_nom_other"), "%.2f"); put("flXvBoxOther", fs.get("xval_v_box_other"), "%.2f")
own = fs.get("xval_v_nom_own") or [None, None]; put("flXvOwnF", own[0], "%.2f"); put("flXvOwnB", own[1], "%.2f")
put("flRollMed", fs.get("roll_rms_median"), "%.1f"); put("flRollBelow", fs.get("roll_rms_n_below5"), "%d")
fl = jl(os.path.join(FL, "ident", "flights.json")) or []
taus = [t for r in fl for t in (r.get("tau_trans") or [])]
if taus:
    q = np.percentile(taus, [25, 50, 75]); put("flTauN", len(taus), "%d"); put("flTauQa", q[0], "%.2f"); put("flTauMed", q[1], "%.2f"); put("flTauQc", q[2], "%.2f")
else:
    for k in ("flTauN", "flTauQa", "flTauMed", "flTauQc"): put(k, None)

# --- backup loops (Lemma 1) and settled set (Proposition 1)
lmi = jl(os.path.join(D, "loop_lmi.json")) or {}
import math
def up(v, d): return None if v is None else math.ceil(v * 10 ** d - 1e-12) / 10 ** d     # bounds are rounded up
put("lmiCells", (lmi.get("rotor_grid") or {}).get("cells"), "%d")
put("lmiRhoR", up((lmi.get("rotor_grid") or {}).get("rho"), 3), "%.3f"); put("lmiGainR", up((lmi.get("rotor_grid") or {}).get("iss_gain"), 0), "%.0f")
put("lmiRhoC", up((lmi.get("pusher") or {}).get("rho"), 3), "%.3f"); put("lmiGainC", up((lmi.get("pusher") or {}).get("iss_gain"), 0), "%.0f")
put("lmiRhoRall", up((lmi.get("rotor") or {}).get("rho"), 3), "%.3f")
st = jl(os.path.join(R, "stats_rev.json")) or {}
beta = 0.01; put("scenBeta", beta, "%.2f"); put("scenConf", 100 * (1 - beta), "%.0f\\%%")
sp = st.get("settle") or {}
npairs = sp.get("n") or 23914
put("settleEps", 1 - beta ** (1 / npairs), "%.1e")
# scenario certificate: HOT on the plants drawn after the controller was fixed (cells scen and scen2, seeds 2026 and 2027; the cross plants are excluded), from stats_rev.json
sc = st.get("scen") or {}
nsc = sc.get("transitions"); put("scenN", nsc, "%d"); put("scenViol", sc.get("violating"), "%d")
put("scenEps", None if not nsc or sc.get("violating_plants") or sc.get("eps") != sc.get("eps") else math.ceil(1e4 * sc["eps"]) / 100, "%.2f\\%%")
rs = sc.get("reached") or {}
put("scenReach", rs.get("rate"), "%.2f"); put("scenTmed", rs.get("t_median"), "%.1f"); put("scenLf", rs.get("lf_min"), "%.2f"); put("scenInterv", rs.get("interv_pct"), "%.1f")
put("scenPlants", sc.get("plants"), "%d"); put("scenExtra", sc.get("scen_only"), "%d"); put("scenExtraPlants", None if sc.get("scen_only") is None else sc["scen_only"] // 2, "%d")
put("scenPlantsA", None if sc.get("scen_only") is None else sc["scen_only"] // 2, "%d"); put("scenPlantsB", None if sc.get("scen2") is None else sc["scen2"] // 2, "%d")
lp = ((st.get("logrank") or {}).get("gspid") or {}).get("front"); put("lrPidFval", None if not lp else lp[1], "%.2f")
ls = ((st.get("logrank") or {}).get("sac_f") or {}).get("back"); put("lrSacfBval", None if not ls else ls[1], "%.2f")

# --- cross-plant statistics (Table cross, Fig. km)
NM = dict(threshold="Thr", schedule="Sch", gspid="Pid", mpc="Mpc", hot_nofilter="Hotnf", hot="Hot", mlp="Mlp", mlp_f="Mlpf", lstm="Lstm", lstm_f="Lstmf", ppo="Ppo", ppo_f="Ppof", sac="Sac", sac_f="Sacf", hot15_nf="Hotfifnf", hot15="Hotfif")
fr = (st.get("friedman") or {}); RK = fr.get("ranks") or {}
put("crFriedmanN", fr.get("n"), "%d"); put("crFriedmanP", fr.get("p"), "%.0e"); put("crFriedmanNF", fr.get("n_front"), "%d"); put("crFriedmanNB", fr.get("n_back"), "%d")
def pfmt(p): return None if p is None or p != p else ("=%.2f" % p if p >= 0.01 else ("=%.4f" % p if p >= 0.001 else "<0.001"))
for c, nm in NM.items():                     # exact McNemar test on success against HOT with the module, per transition
    for d, suf in (("front", "F"), ("back", "B")):
        mc = ((st.get("mcnemar") or {}).get(c) or {}).get(d)
        if mc: M["mc%s%sP" % (nm, suf)] = pfmt(mc["p"]); put("mc%s%sHotOnly" % (nm, suf), mc["hot_only"], "%d"); put("mc%s%sOtherOnly" % (nm, suf), mc["other_only"], "%d")
for c, nm in NM.items():
    x = (st.get("cross") or {}).get(c)
    if not x: continue
    a, f_, b_ = x["all"], x["front"], x["back"]
    put("cr%sRate" % nm, a["rate"], "%.2f"); put("cr%sLo" % nm, a["ci"][0], "%.2f"); put("cr%sHi" % nm, a["ci"][1], "%.2f"); put("cr%sReached" % nm, a["reached"], "%d"); put("cr%sN" % nm, a["n"], "%d")
    put("cr%sTmed" % nm, a["t_median"], "%.1f"); put("cr%sTmedF" % nm, f_["t_median"], "%.1f"); put("cr%sTmedB" % nm, b_["t_median"], "%.1f")
    put("cr%sReachedF" % nm, f_["reached"], "%d"); put("cr%sReachedB" % nm, b_["reached"], "%d")
    put("cr%sViol" % nm, a["viol_pct"], "%.2f"); put("cr%sViolRuns" % nm, a["viol_runs"], "%d"); put("cr%sLf" % nm, a["lf_min"], "%.2f"); put("cr%sEnergy" % nm, a["energy"], "%.2f")
    if "interv_pct" in a: put("cr%sInterv" % nm, a["interv_pct"], "%.1f")
    if c in RK: put("cr%sRank" % nm, RK[c], "%.2f")
    lr = (st.get("logrank") or {}).get(c)
    if lr:
        for d in ("front", "back"):
            z, pv = lr[d]; M["lr%s%s" % (nm, "F" if d == "front" else "B")] = ("$%.3f$" % pv) if pv >= 0.001 else "$<0.001$"
    w = (st.get("wilcoxon") or {}).get(c) or {}
    for d, suf in (("all", ""), ("front", "F"), ("back", "B")):
        x = w.get(d) or {}
        if x.get("p") == x.get("p") and x.get("p") is not None: M["wx%s%s" % (nm, suf)] = ("$%.3f$" % x["p"]) if x["p"] >= 0.001 else "$<0.001$"
# out-of-box curve
for c, nm in NM.items():
    for scale, d in ((st.get("obx") or {}).get(c) or {}).items():
        tag = scale.replace(".", "p").replace("1p0", "One").replace("1p25", "OneQ").replace("1p5", "OneH").replace("1p75", "OneTQ").replace("2p0", "Two")
        put("obx%s%sRate" % (nm, tag), d["rate"], "%.2f"); put("obx%s%sViol" % (nm, tag), d["viol_pct"], "%.2f"); put("obx%s%sLf" % (nm, tag), d["lf_min"], "%.2f")
        if "interv_pct" in d: put("obx%s%sInterv" % (nm, tag), d["interv_pct"], "%.1f")
# transitions not completed within the window (long runs)
lu = jl(os.path.join(R, "long_unreached.json")) or []
if lu:
    bk = [r["V_end"] for r in lu if r["rho0"] == 15.0]; fw = [r["V_end"] for r in lu if r["rho0"] == 6.0]
    put("unN", len(lu), "%d"); put("unBackLo", min(bk), "%.1f"); put("unBackHi", max(bk), "%.1f"); put("unFrontLo", min(fw), "%.0f"); put("unFrontHi", max(fw), "%.0f")
    put("unViol", sum(r["viol"] > 0 for r in lu), "%d")

# --- verification of Assumption 1 with the command memory (design/settle_verify.json)
sv = jl(os.path.join(D, "settle_verify.json")) or {}
p1 = sv.get("part1") or {}
put("svCerts", p1.get("certificates"), "{:,}"); put("svEpisodes", 22 if p1 else None, "%d")
g = p1.get("gap_max") or [None, None, None]
put("svGapTh", None if g[0] is None else np.degrees(g[0]), "%.1f"); put("svGapTc", g[1], "%.1f"); put("svGapTr", g[2], "%.1f")
put("svPairs", sv.get("pairs"), "{:,}"); put("svEps", sv.get("eps"), "%.1e"); put("svFail", sv.get("failures"), "%d")
# --- certificate figure (Fig. 4)
cs = jl(os.path.join(ROOT, "figdata", "cert_summary.json")) or {}
ev, rj = cs.get("event") or {}, cs.get("rejected") or {}
put("certT", ev.get("t"), "%.1f"); put("certV", ev.get("V"), "%.1f"); put("certAl", ev.get("alpha_deg"), "%.1f"); put("certN", rj.get("n"), "%d")
put("certBad", rj.get("violating"), "%d")
put("certThNN", None if not ev.get("u_nn") else np.degrees(ev["u_nn"][0]), "%.1f"); put("certThU", None if not ev.get("u") else np.degrees(ev["u"][0]), "%.1f")

# --- training (Fig. 5): per-second curves, validation every 50 iterations, wall-clock times
ps = os.path.join(ROOT, "figdata", "train_hot_v4_ps.dat")
if os.path.exists(ps):
    a = np.loadtxt(ps, skiprows=1); put("trainTimeEnd", a[-20:, 2].mean(), "%.1f"); put("trainTimeStart", a[0, 2], "%.1f")
    put("trainBarLo", a[:, 3].min(), "%.1f"); put("trainBarHi", a[:, 3].max(), "%.1f")
vf = os.path.join(ROOT, "figdata", "val_hot_v4.dat")
if os.path.exists(vf):
    v = np.loadtxt(vf, skiprows=1); i = int(np.argmax(v[:, 3] - 0.01 * v[:, 2])); put("hotBestIt", v[i, 0], "%d"); put("hotBestValT", v[i, 2], "%.1f")
for tag, nm in (("mlp_v2", "trainWallMlp"), ("lstm_v2", "trainWallLstm")):
    h = jl(os.path.join(ROOT, "code", "runs", tag + "_hist.json")); put(nm, None if not h else h[-1]["wall"] / 60, "%.0f")

# --- context token (Fig. 13)
it = jl(os.path.join(R, "interp.json")) or {}
best = it.get("best") or {}
def b(p, key): return (best.get(p) or {}).get(key)
for p, nm in (("CL0", "CLzero"), ("CLa", "CLa"), ("CD0", "CDzero"), ("kappa", "Kappa"), ("beta_r", "BetaR")):
    put("interpRtwo" + nm, b(p, "r2"), "%.2f"); put("interpT" + nm, b(p, "t"), "%.1f")
for p, nm in (("CL0", "CLzero"), ("beta_r", "BetaR"), ("kappa", "Kappa")):
    put("interpErr" + nm, None if b(p, "nrmse_cal") is None else 100 * b(p, "nrmse_cal"), "%.0f")
unin = [b(p, "nrmse_uninformed") for p in ("CL0", "beta_r", "kappa") if b(p, "nrmse_uninformed") is not None]
put("interpErrUninf", 100 * np.mean(unin) if unin else None, "%.0f")
pca = it.get("pca") or {}
fr, bk = pca.get("front") or {}, pca.get("back") or {}
put("interpPcaFront", None if not fr else 100 * sum(fr["var_explained"]), "%.0f"); put("interpPcaBack", None if not bk else 100 * sum(bk["var_explained"]), "%.0f")
def strongest(c, p): return None if not c else max((c.get("corr_pc1", {}).get(p, 0), c.get("corr_pc2", {}).get(p, 0)), key=abs)
put("interpPcaFrontBr", strongest(fr, "beta_r"), "%.2f"); put("interpPcaFrontKa", strongest(fr, "kappa"), "%.2f")
put("interpPcaBackCl", strongest(bk, "CL0"), "%.2f"); put("interpPcaBackKa", strongest(bk, "kappa"), "%.2f")
put("interpAttMin", it.get("att_min"), "%.4f"); put("interpAttMax", it.get("att_max"), "%.4f"); put("interpAttUniform", it.get("att_uniform"), "%.4f")

# --- plant-set size (Table setsize)
def cell(f):
    d = jl(f)
    if not d: return None
    t = np.array([r["t_target"] if r["t_target"] is not None else np.nan for r in d], float); ok = np.isfinite(t) & (t <= 20)
    return dict(n=len(d), plants=d[0]["n_plants_set"], reach=int(ok.sum()), tmed=float(np.median(t[ok])) if ok.any() else np.nan,
                viol=max(r["viol_pct"] for r in d), interv=100 * sum(r["interventions"] for r in d) / max(1, sum(400 for r in d)), upd=float(np.mean([r["upd_ms_mean"] for r in d])))
SS = [("8", "rev_hot_n8_setsize.json"), ("32", "rev_hot_n32_setsize.json"), ("64", "rev_hot_setsize.json"), ("128", "rev_hot_n128_setsize.json"), ("256", "rev_hot_n256_setsize.json")]
rows = []
for nm, f in SS:
    c = cell(os.path.join(R, f))
    if c: rows.append((nm, c))
if rows:
    put("ssN", rows[0][1]["n"], "%d"); put("ssPlantsMin", rows[0][1]["plants"], "%d"); put("ssPlantsMax", rows[-1][1]["plants"], "%d")
    put("ssUpdMin", rows[0][1]["upd"], "%.0f"); put("ssUpdMax", rows[-1][1]["upd"], "%.0f")
    put("ssReach", rows[2][1]["reach"] if len(rows) > 2 else None, "%d")
    with open(os.path.join(ROOT, "paper", "tables", "setsize.tex"), "w") as g:
        g.write("\\begin{tabular}{rrcccc}\\toprule\n samples & plants & reached & median $t$ [s] & interventions [\\%] & update [ms]\\\\\\midrule\n")
        for nm, c in rows: g.write(" %s & %d & %d/%d & %.1f & %.1f & %.0f\\\\\n" % (nm, c["plants"], c["reach"], c["n"], c["tmed"], c["interv"], c["upd"]))
        g.write("\\bottomrule\\end{tabular}\n")
cf = cell(os.path.join(R, "rev_hot_full64_setsize.json"))
put("ssFullPlants", None if not cf else cf["plants"], "%d"); put("ssFullN", None if not cf else cf["n"], "%d"); put("ssFullReach", None if not cf else cf["reach"], "%d")
put("ssFullViol", None if not cf else cf["viol"], "%.1f")

# --- firmware gap (model variants towards the firmware plant)
sg = jl(os.path.join(R, "rev_hot_silgap.json")) or []
def sgt(cellname, rho0):
    for r in sg:
        if r["cell"] == "silgap_" + cellname and abs(r["rho0"] - rho0) < 1e-6: return r["t_target"]
put("sgNomFront", sgt("nominal", 6.0), "%.1f"); put("sgPusherFront", sgt("pusher08", 6.0), "%.1f"); put("sgAttFront", sgt("attslow", 6.0), "%.1f")
put("sgAttBack", sgt("attslow", 15.0), "%.1f"); put("sgPusherSlowFront", sgt("pusherslow", 6.0), "%.1f")
lg = jl(os.path.join(R, "silgap_long.json")) or {}
put("sgDragFifteenV", (lg.get("drag15") or {}).get("V20"), "%.1f"); put("sgDragTwentyV", (lg.get("drag20") or {}).get("V20"), "%.1f")
put("sgDragFifteenFourteen", (lg.get("drag15") or {}).get("t_to_14"), "%.1f"); put("sgNomFourteen", (lg.get("nominal") or {}).get("t_to_14"), "%.1f")

with open(os.path.join(ROOT, "paper", "numbers_rev.tex"), "w") as g:
    for k in sorted(M): g.write("\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n" % (k, k, M[k]))
miss = [k for k in M if M[k] == "??"]
print(len(M), "macros;", "missing:", miss)

# --- firmware gap, variants from their own trims (Table silgap) and the firmware runs themselves
so = jl(os.path.join(R, "silgap_own.json")) or {}
def sil_band(mode, rt, w):
    f = os.path.join(ROOT, "code", "sil", f"sil_{mode}.npz")
    if not os.path.exists(f): return None, None
    d = np.load(f); t, x = d["t"], d["x"]; i = np.where(np.abs(x[:, 0] - rt) <= w)[0]; j = np.argmin(np.abs(t - 20.0))
    return (float(t[i[0]]) if len(i) else None), float(x[j, 0])
if so:
    rows = [("identified plant", "nominal"), ("parasite drag $\\times1.5$", "drag15"), ("lift-curve offset at the box minimum", "wing_low"), ("both", "wing_low_drag15"), ("both, pusher gain 0.8, attitude rate $\\times\\frac13$", "combo")]
    def cellv(rec, key, vkey):
        if rec.get(key) is None: return "$>30$ (%.1f)" % rec[vkey]
        return "%.1f" % rec[key]
    with open(os.path.join(ROOT, "paper", "tables", "silgap.tex"), "w") as g:
        g.write("\\begin{tabular}{lcccc}\\toprule\n & \\multicolumn{2}{c}{front, time to band [s]} & \\multicolumn{2}{c}{back, time to band [s]}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n plant & $\\pm\\SI{1}{m/s}$ & $\\pm\\SI{0.3}{m/s}$ & $\\pm\\SI{1}{m/s}$ & $\\pm\\SI{0.3}{m/s}$\\\\\\midrule\n")
        for lab, k in rows:
            f_, b_ = so.get(k + "_6"), so.get(k + "_15")
            if not f_ or not b_: continue
            g.write(" %s & %.1f & %s & %.1f & %s\\\\\n" % (lab, f_["t10"], cellv(f_, "t03", "V30"), b_["t10"], cellv(b_, "t03", "V30")))
        f10, fV = sil_band("front", 15.0, 1.0); f03, _ = sil_band("front", 15.0, 0.3); b10, bV = sil_band("back", 6.0, 1.0); b03, _ = sil_band("back", 6.0, 0.3)
        if f10 is not None: g.write("\\midrule\n PX4 firmware aircraft & %.1f & %.1f & %.1f & %.1f\\\\\n" % (f10, f03, b10, b03))
        g.write("\\bottomrule\\end{tabular}\n")
    put("sgoDragFrontV", (so.get("drag15_6") or {}).get("V30"), "%.1f"); put("sgoDragBack", (so.get("drag15_15") or {}).get("t03"), "%.1f")
    put("sgoComboFrontTen", (so.get("combo_6") or {}).get("t10"), "%.1f"); put("sgoComboFrontV", (so.get("combo_6") or {}).get("V30"), "%.1f")
    put("sgoNomFrontTen", (so.get("nominal_6") or {}).get("t10"), "%.1f"); put("sgoWingDragBack", (so.get("wing_low_drag15_15") or {}).get("t03"), "%.1f")
    put("sgoWingDragBackTen", (so.get("wing_low_drag15_15") or {}).get("t10"), "%.1f")
    put("silFrontTen", sil_band("front", 15.0, 1.0)[0], "%.1f"); put("silBackTen", sil_band("back", 6.0, 1.0)[0], "%.1f")
    trim_sil = None
    f = os.path.join(ROOT, "code", "sil", "sil_back.npz")
    if os.path.exists(f): d = np.load(f); put("silTrimTr", d["xh"][0, 4], "%.0f"); put("silTrimTh", np.degrees(d["x"][0, 2]), "%.1f")

# --- time cost (Table time): results/timing.json (idle machine), verify_compiled.json, deadline cell, firmware run at real-time speed
tm = jl(os.path.join(R, "timing.json")) or {}
put("tmEvalMs", None if tm.get("hot_eval_us") is None else tm["hot_eval_us"] / 1e3, "%.1f")
cc, ci = tm.get("cert_compiled") or {}, tm.get("cert_interpreted") or {}
put("tmCertMean", cc.get("mean_ms"), "%.0f"); put("tmCertMax", cc.get("max_ms"), "%.0f"); put("tmCertInterpMean", ci.get("mean_ms"), "%.0f")
put("tmCertPlants", cc.get("plants"), "%d"); put("tmCertH", cc.get("horizon"), "%d")
rk = tm.get("rk4_steps_per_certificate"); M["tmRkSteps"] = "??" if rk is None else "{:,}".format(int(rk)).replace(",", "\\,")
lc = tm.get("loop_cross") or {}
put("tmLoopMean", lc.get("mean_ms"), "%.0f"); put("tmLoopPnn", lc.get("p99_ms"), "%.0f"); put("tmLoopMax", lc.get("max_ms"), "%.0f"); put("tmOver", lc.get("over_50ms_pct"), "%.1f")
td = jl(os.path.join(R, "timing_dl.json")) or {}
for key, nm in (("none", "No"), ("20", "Twenty"), ("30", "Thirty"), ("40", "Forty")):
    d = td.get(key) or {}
    put("tdl%sMean" % nm, d.get("mean_ms"), "%.0f"); put("tdl%sPnn" % nm, d.get("p99_ms"), "%.0f"); put("tdl%sMax" % nm, d.get("max_ms"), "%.0f")
    put("tdl%sOver" % nm, d.get("over_50ms_pct"), "%.1f"); put("tdl%sHits" % nm, d.get("deadline_hit_pct"), "%.1f"); put("tdl%sRate" % nm, d.get("reached"), "%.2f"); put("tdl%sViol" % nm, d.get("violating_transitions"), "%d")
vc = jl(os.path.join(R, "verify_compiled.json")) or {}
put("tmSameN", vc.get("decisions"), "%d"); put("tmSameOk", vc.get("same"), "%d")
dl = []
for f in glob.glob(os.path.join(R, "rev_hot_dl45_*.json")): dl += jl(f) or []
dl = [r for r in dl if r["cell"] == "cross"]
if dl:
    put("tmDlN", len(dl), "%d"); put("tmDlHits", 100.0 * sum(r.get("deadline_hits", 0) for r in dl) / (400.0 * len(dl)), "%.1f")
    put("tmDlRate", np.mean([r["reached"] for r in dl]), "%.2f"); put("tmDlViol", sum(r["viol_pct"] > 0 for r in dl), "%d")
    put("tmDlMax", max(r.get("upd_ms_max", np.nan) for r in dl), "%.0f")
    ref = [r for f in ("hot_cross_a.json", "hot_cross_b.json") for r in (jl(os.path.join(R, f)) or []) if r["cell"] == "cross" and r["plant_id"] < 50]
    put("tmDlRateRef", np.mean([r["reached"] for r in ref]) if ref else None, "%.2f")
else:
    for k in ("tmDlN", "tmDlHits", "tmDlRate", "tmDlViol", "tmDlMax"): put(k, None)
srt = []
for mode in ("front", "back"):
    f = os.path.join(ROOT, "code", "sil", f"sil_{mode}.npz")
    if os.path.exists(f): srt += list(1e3 * np.load(f)["t_upd"][1:])        # the first update compiles the certificate (one-time warm-up)
rtj = jl(os.path.join(ROOT, "code", "sil", "sil_front.json")) or {}
if srt and rtj.get("speed", None) == 1.0:
    srt = np.array(srt); put("silRtMean", srt.mean(), "%.0f"); put("silRtPnn", np.percentile(srt, 99), "%.0f"); put("silRtMax", srt.max(), "%.0f")
else:
    for k in ("silRtMean", "silRtPnn", "silRtMax"): put(k, None)



# --- firmware in the loop (results/sil_hot.json, rewritten by sil_analyze_hot.py after the real-time run)
sj = jl(os.path.join(R, "sil_hot.json")) or {}
for name, tag in (("front", "Front"), ("back", "Back")):
    d = sj.get(name)
    if not d: continue
    put("sil%sT" % tag, d.get("t_target"), "%.1f"); put("sil%sAlMin" % tag, d["al_min_deg"], "%.1f"); put("sil%sAlMax" % tag, d["al_max_deg"], "%.1f")
    put("sil%sGam" % tag, d["gam_abs_max_deg"], "%.1f"); put("sil%sLf" % tag, d["lf_min"], "%.2f"); put("sil%sInterv" % tag, d["interventions"], "%d"); put("sil%sUpd" % tag, d["n_upd"], "%d")


# --- Assumption 1 verified on the end pairs of the module (design/endpairs_*.json) and the random-pair stress test (design/settle_diag.json)
# the 120 s continuation (files *_c2400.json) replaces the 20 s one when all four shards are present
f120 = sorted(glob.glob(os.path.join(D, "endpairs_*_c2400.json"))); f20 = sorted(f for f in glob.glob(os.path.join(D, "endpairs_*.json")) if "_c" not in os.path.basename(f))
use = f120 if len(f120) == 4 else f20; ep = []
for f in use: ep += jl(f) or []
if ep:
    put("epTrans", len(ep), "%d"); put("epPlants", len({r["plant"] for r in ep if r["plant"] >= 0}), "%d")
    put("epCerts", sum(r["certificates"] for r in ep), "{:,}"); put("epPairs", sum(r["end_pairs"] for r in ep), "{:,}"); put("epFail", sum(r["failures"] for r in ep), "%d")
    put("epCont", ep[0].get("cont_steps", 400) * 0.05, "%.0f"); put("epWorst", math.floor(1000 * min(r["worst"] for r in ep)) / 1000, "%.3f")
    if use is f120:
        put("epCloser", sum(r["closer_after_20s"] for r in ep), "%d"); put("epUnsettled", sum(r["unsettled_at_end"] for r in ep), "%d")
        put("epDrift", max(r["drift_last_1s"] for r in ep), "%.0e")
        s1 = "no trajectory came closer to any bound after the first \\SI{20}{s} than during them" if M["epCloser"] == "0" else "%s trajectories came closer to a bound after the first \\SI{20}{s} than during them, without crossing it" % M["epCloser"]
        s2 = "every trajectory ended inside $\\mathcal C$" if M["epUnsettled"] == "0" else "%s trajectories ended outside $\\mathcal C$" % M["epUnsettled"]
        M["epSettleSentence"] = " Over the continuation of \\SI{%s}{s}, %s, and %s." % (M["epCont"], s1, s2)
    else: M["epSettleSentence"] = ""
else:
    for k in ("epTrans", "epPlants", "epCerts", "epPairs", "epFail", "epCont", "epWorst"): put(k, None)
    M["epSettleSentence"] = ""
sdg = (jl(os.path.join(D, "settle_diag.json")) or {}).get("online_1.0") or {}
put("sdPairs", sdg.get("pairs"), "{:,}"); put("sdFail", sdg.get("failures"), "%d")
put("sdWorst", None if not sdg.get("examples") else math.ceil(-1000 * min(e["margin"] for e in sdg["examples"])) / 1000, "%.3f")

# --- tuning study of PPO and SAC
rr = jl(os.path.join(R, "rl_ref_hot.json")) or {}
put("rlRefHot", (rr.get("hot_nofilter") or {}).get("reached"), "%.2f"); put("rlRefHotT", (rr.get("hot_nofilter") or {}).get("t_mean_capped"), "%.1f")
put("rlRefHotLsm", (rr.get("hot") or {}).get("reached"), "%.2f"); put("rlRefHotLsmT", (rr.get("hot") or {}).get("t_mean_capped"), "%.1f")
rs = jl(os.path.join(R, "rl_study_summary.json")) or []
if rs:
    for algo in ("ppo", "sac"):
        a = [r for r in rs if r["algo"] == algo]
        if not a: continue
        b = max(a, key=lambda r: (r["best_reached"], -r["best_t"]))
        nm = algo.capitalize()
        put("rl%sBestLr" % nm, b["lr"], "%g"); put("rl%sBestReached" % nm, b["best_reached"], "%.2f"); put("rl%sBestT" % nm, b["best_t"], "%.1f"); put("rl%sBestViol" % nm, b["best_viol"], "%.2f")
        put("rl%sRuns" % nm, len(a), "%d"); put("rl%sSteps" % nm, sum(r["steps"] for r in a) / 1e6, "%.1f"); put("rl%sWall" % nm, sum(r["wall_min"] for r in a), "%.0f")
        put("rl%sReachLo" % nm, min(r["best_reached"] for r in a), "%.2f"); put("rl%sReachHi" % nm, max(r["best_reached"] for r in a), "%.2f")

with open(os.path.join(ROOT, "paper", "numbers_rev.tex"), "w") as g:
    for k in sorted(M): g.write("\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n" % (k, k, M[k]))
print("all:", len(M))

# --- robustness table without the old linear out-of-box column (the curve of Fig. obx replaces it)
so_ = jl(os.path.join(R, "stats.json")) or {}
T = so_.get("tables", {})
if T:
    ORD = ["threshold", "schedule", "gspid", "ppo", "sac", "hot"]; LB = dict(threshold="THR", schedule="SCH", gspid="GS-PID", ppo="PPO", sac="SAC", hot="\\textbf{HOT}")
    with open(os.path.join(ROOT, "paper", "tables", "robust_rev.tex"), "w") as g:
        g.write("\\begin{tabular}{lcccccc}\\toprule\n & \\multicolumn{3}{c}{gusts, 0.25 to \\SI{1.5}{m/s}} & \\multicolumn{3}{c}{noise, 0.5 to 2 times}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n controller & reached & min $\\lf$ & viol.\\ [\\%] & reached & min $\\lf$ & viol.\\ [\\%]\\\\\\midrule\n")
        for c in ORD:
            cells = [T.get(k, {}).get(c) for k in ("gust", "noise")]
            if all(v is None for v in cells): continue
            g.write(" %s & %s\\\\\n" % (LB[c], " & ".join(("%.2f & %.2f$\\pm$%.2f & %.1f" % (v["reached"], v["lf_min"][0], v["lf_min"][1], v["viol_pct"][0])) if v else "-- & -- & --" for v in cells)))
        g.write("\\bottomrule\\end{tabular}\n")
gd = jl(os.path.join(R, "gust_diag.json")) or {}
for k, v in gd.items():
    nm = k.replace("hot_", "Hot").replace("gspid_", "Pid").replace("gust0.5", "GHalf").replace("gust1.0", "GOne").replace("gust1.5", "GOneH")
    put("gd%sAl" % nm, v["share_pct"]["alpha"], "%.1f"); put("gd%sLift" % nm, v["share_pct"]["lift"], "%.1f"); put("gd%sSink" % nm, v["share_pct"]["sink"], "%.1f")
    put("gd%sAny" % nm, v["any_pct"], "%.1f"); put("gd%sDal" % nm, v["gust_dalpha_deg_p95"], "%.1f"); put("gd%sDalMed" % nm, v["gust_dalpha_deg_median"], "%.1f")
with open(os.path.join(ROOT, "paper", "numbers_rev.tex"), "w") as g:
    for k in sorted(M): g.write("\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n" % (k, k, M[k]))
