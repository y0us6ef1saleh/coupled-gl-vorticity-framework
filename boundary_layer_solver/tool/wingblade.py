#!/usr/bin/env python3
"""wingblade.py - engineer-facing driver for the validated pieces of the amplitude/boundary-layer package.

  python tool/wingblade.py selftest                       # run the built-in validation tests (minutes)
  python tool/wingblade.py run  case.json [--out outdir]  # run a case (see tool/examples/*.json and tool/README_TOOL.md)

Case types
  "airfoil"      : 2-D (or infinite-swept) airfoil: panel method -> boundary layer -> local LST -> TS N-factor (e^N), transition location at N_crit,
                   optional stationary crossflow N for sweep > 0.   (Stage 1 / Stage 2 of RESULTS.md)
  "concave_wall" : attached boundary layer on a concave wall (e.g. turbine-blade pressure side) with PRESCRIBED Ue(s) and wall radius R(s),
                   optional frame rotation: Goertler number G_theta, neutral value, local spatial growth, integrated local N_G per spanwise wavelength.
                   (Stage 3 of RESULTS.md)
  "turbine_stage": textbook meanline model of one axial stage (velocity triangles): actual and optimal blade-speed ratio u/c1, efficiency, specific work, power, static pressure drops.
                   (tool/turbine_stage.py; independent of the boundary-layer solver)
Every result carries explicit validity flags.  Read the WARNINGS block of the report: the tool does NOT predict transition from Goertler vortices;
it gives the parallel-flow indicator that the package validated (Taylor-Couette, Rayleigh-Benard analogue, Smith 1955 within ~10% for A>=3).
"""
import sys, os, json, subprocess, re, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

WARN_COMMON = [
    "Inviscid panel-method Ue and a laminar boundary layer; no free-stream turbulence, roughness, compressibility, or separation-bubble physics.",
    "N-factor values are indicators; the transition N_crit must come from the user's own facility/experiment calibration.",
]

def _env():
    e = os.environ.copy(); e['PYTHONPATH'] = os.pathsep.join([ROOT, os.path.join(ROOT, 'scripts', 'airfoil_stage1'), e.get('PYTHONPATH', '')]); return e

# ------------------------------------------------------------------------------------------------------------------ airfoil
def _check(p, what, out):
    """v44: a failed sub-run must stop the tool; before, a crash was reported as 'transition not reached'"""
    if p.returncode != 0 or 'Traceback (most recent call last)' in out:
        raise RuntimeError('%s FAILED (exit %d). Last lines of its log:\n%s' % (what, p.returncode, '\n'.join(out.strip().splitlines()[-8:])))
def run_airfoil(cfg, outdir):
    a = cfg['airfoil']
    if a.get('ue_file'):       # surface-speed table (s/c, Ue/Uref), e.g. from tool/cascade.py
        code = 'ue:' + (a['ue_file'] if os.path.isabs(a['ue_file']) else os.path.abspath(os.path.join(cfg.get('_case_dir', '.'), a['ue_file'])))
    elif a.get('coords_file'):   # v44: relative paths are tried against the working directory, then against the folder of the case file
        cands = [a['coords_file']] if os.path.isabs(a['coords_file']) else [os.path.abspath(a['coords_file']), os.path.join(cfg.get('_case_dir', '.'), a['coords_file'])]
        found = [c for c in cands if os.path.isfile(c)]
        if not found: raise FileNotFoundError('coords_file not found; tried: ' + '; '.join(cands))
        code = 'file:' + os.path.abspath(found[0])
    else: code = str(a['naca'])
    aoa = float(a['alpha_deg']); Rec = float(a['Re_c']); sweep = float(a.get('sweep_deg', 0.0))
    fast = a.get('resolution', 'nominal')
    NB, nf, nst = (70, 14, 45) if fast == 'nominal' else ((50, 8, 30) if fast == 'fast' else (90, 20, 60))
    res = {'warnings': list(WARN_COMMON)}
    t = time.time()
    cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'airfoil_stage1', 'run_airfoil.py'), code, str(aoa), str(Rec), 'tool', str(NB), str(nf), str(nst)]
    p = subprocess.run(cmd, cwd=outdir, env=_env(), capture_output=True, text=True); out = p.stdout + p.stderr
    open(os.path.join(outdir, 'airfoil_ts.log'), 'w').write(out)
    _check(p, 'airfoil (TS) run', out)
    res['ts_log'] = 'airfoil_ts.log'; crossings = {}
    for mm in re.finditer(r'N=(\d+) reached at s/c = (\S+)', out):
        crossings[int(mm.group(1))] = mm.group(2)
    res['ts_N_crossings_s_over_c'] = crossings
    sep = re.search(r'laminar separation \(tau<=0\) at s/c = ([0-9.eE+-]+)', out)
    if sep: res['laminar_separation_s_over_c'] = float(sep.group(1)); res['warnings'].append("Laminar separation of the direct boundary-layer solver at s/c = %.3f: results downstream of it use the unvalidated plateau model and must NOT be used." % float(sep.group(1)))
    Nc = float(a.get('N_crit', 9))
    res['N_crit'] = Nc
    try:   # v44: N_crit need not be an integer; transition from the saved N envelope, reported as s/c AND x/c
        import pickle, numpy as _np
        d = pickle.load(open(os.path.join(outdir, 'airfoil_tool.pkl'), 'rb')); xq = d['xs'] / d['sq']; env = d['env']; jj = _np.where(env >= Nc)[0]
        if len(jj) and jj[0] > 0:
            k = jj[0]; st = float(xq[k-1] + (Nc - env[k-1]) / (env[k] - env[k-1]) * (xq[k] - xq[k-1]))
            res['transition_s_over_c_TS'] = round(st, 4)
            xcs = d.get('xc_s')
            res['transition_x_over_c_TS'] = round(float(_np.interp(st, xcs['s'], xcs['x'])), 4) if xcs else round(st, 4)
            res['note_s_vs_x'] = 's/c = arc length from the stagnation point / chord; x/c = chordwise position (published tables use x/c)' if xcs else 'Cp-table mode: s = x'
        else: res['transition_s_over_c_TS'] = 'not reached' if not len(jj) else 'before first station'; res['transition_x_over_c_TS'] = res['transition_s_over_c_TS']
    except Exception as e:
        res['transition_s_over_c_TS'] = crossings.get(int(Nc), 'not reached'); res['warnings'].append('N-envelope interpolation failed (%r); integer crossings used' % (e,))
    res['warnings'].append("Stage 1 (TS): compared with the published LST/PSE transition locations of Halila, Fidkowski & Martins (2019, Table 2; NACA 0012, alpha=0, Ncrit=8.14, Re_c 1-15e6): within 1.6% of their LST in all five cases (RESULTS 32; 70 BL points/14 frequencies/60 stations: resolution 'nominal' or finer). That reference is itself a computation (compressible M=0.1, XFOIL Cp), not an experiment; no experimental airfoil comparison yet; the nonzero-alpha and swept cases have no published benchmark.")
    res['seconds_ts'] = round(time.time()-t)
    if sweep > 0 and a.get('run_crossflow', False):
        t = time.time()
        cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'airfoil_stage1', 'run_swept.py'), code, str(aoa), str(Rec), str(sweep), 'tool', str(NB), str(int(a.get('n_beta', 20))), str(int(a.get('n_stations', 35)))]
        p = subprocess.run(cmd, cwd=outdir, env=_env(), capture_output=True, text=True); out2 = p.stdout + p.stderr
        open(os.path.join(outdir, 'airfoil_crossflow.log'), 'w').write(out2); _check(p, 'crossflow run', out2); res['crossflow_log'] = 'airfoil_crossflow.log'
        res['crossflow_N'] = {int(mm.group(1)): mm.group(2) for mm in re.finditer(r'N_CF=(\d+) at s/c = (.*)', out2)}
        res['warnings'] += ["Crossflow: stationary waves only; beta >= 1.3/L0 modes are noise-level; only s/c upstream of laminar separation are valid; lst3d matches the FSC published table to 1.5e-4 but there is NO published swept-wing benchmark; travelling waves and non-parallel effects are not included."]
        res['seconds_crossflow'] = round(time.time()-t)
    elif sweep > 0:
        res['warnings'].append("sweep > 0 but run_crossflow=false: crossflow not evaluated (takes ~15-30 min).")
    return res

# ------------------------------------------------------------------------------------------------------------------ concave wall
def _fun(spec, name):
    """number | [[s,val],...] table | python expression in 's' (numpy available as np)"""
    from scipy.interpolate import PchipInterpolator
    if isinstance(spec, (int, float)): return lambda s: float(spec)+0*np.asarray(s)
    if isinstance(spec, list):
        t = np.array(spec, float); return PchipInterpolator(t[:, 0], t[:, 1], extrapolate=True)
    if isinstance(spec, str):
        code = compile(spec, name, 'eval'); return lambda s: eval(code, {'__builtins__': {}}, {'s': np.asarray(s), 'np': np})
    raise ValueError(name)


def _fs_H_dstar(m):
    """Falkner-Skan shape factor and delta*/L0 (xi=1) for exponent m"""
    from blsolver.bl import fs_profile
    sol = fs_profile(m, emax=40.0).sol; eta = np.linspace(0, 39.9, 4000); f, fp, fpp = sol(eta); c = np.sqrt((m+1)/2)
    ds = np.trapezoid(1-fp, eta)/c; th = np.trapezoid(fp*(1-fp), eta)/c; return ds/th, ds

def saturation_estimate(H, lam_dstar, ratio, rot_dummy=0.0):
    """Landau saturation on the locally equivalent frozen Falkner-Skan profile (matched H, lambda*delta*, G^2/Gc^2); Re0=100 (parametric).
    returns dict(m, beta0, beta2, gamma, A_sat, valid)"""
    from scipy.optimize import brentq
    from blsolver.gortler_landau import landau
    mm = brentq(lambda m: _fs_H_dstar(m)[0]-H, 0.0, 1.0) if H < 2.58 else 0.0 if abs(H-2.5911) < 0.02 else None
    if mm is None: return dict(m=None, note="H=%.2f outside Falkner-Skan accelerated range (H<2.58 uses m>0; adverse gradients not covered)" % H)
    lam = lam_dstar/_fs_H_dstar(mm)[1]
    r = landau(mm, 0.0, lam, ratio, Re0=100.0, amps=(0.004, 0.008, 0.016), nm=3, span=1.0)
    b0, b2, g = r['beta0'], r['beta2'], r['gamma']
    A2 = (-b0+np.sqrt(b0**2+4*b2*g))/(2*b2) if (b2 > 0 and g > 0) else np.nan
    A = float(np.sqrt(A2)) if A2 == A2 else np.nan
    return dict(m=float(mm), lam_L0=float(lam), beta0=float(b0), beta2=float(b2), gamma=float(g), A_sat=A, valid=bool(A == A and A <= 0.15))


def marched_gain(cfg_w, lamz, Ue, Rf, sq, s0, s1, bl):
    """non-similar linear march on the actual BL: ln(sqrt(E)) gain between the first and last station for three different initial vortices (spread = non-uniqueness)"""
    from blsolver.gortler_blade import MarchBL, march_blade, initial_vortex
    m = MarchBL(bl, N=70); kapf = lambda xi: -1.0/(sq*float(Rf(xi))); out = []
    ds_ = float(cfg_w.get('march_dxi', 0.001))
    for lz in lamz:
        lam = 2*np.pi/(sq*lz); g = []
        for y0, p in ((2.5, 2), (1.5, 2), (4.0, 3)):
            xs, E, um, q = march_blade(m, sq, lam, kapf, s0, s1, ds_, initial_vortex(m, lam, y0, p), every=10)
            a = np.sqrt(E); g.append((xs, a))
        out.append(dict(lambda_z_over_c=float(lz), s=g[0][0].tolist(), ln_amp=[np.log(a/a[0]).tolist() for _, a in g]))
    return out

def run_concave_wall(cfg, outdir):
    from blsolver.bl import BL
    from blsolver.gortler import cheb, spatial_gamma, neutral_G2_profile
    w = cfg['concave_wall']; Rec = float(w['Re_c']); sq = np.sqrt(Rec)
    Ue = _fun(w['Ue'], 'Ue'); Rf = _fun(w['R_over_c'], 'R_over_c'); Om = float(w.get('rotation_Omega_c_over_Uref', 0.0))
    s0, s1 = float(w.get('s_start', 0.004)), float(w.get('s_end', 0.9)); lamz = np.array(w.get('wavelengths_over_c', [0.004, 0.008, 0.016, 0.032]), float)
    h = 1e-4; dUe = lambda s: (Ue(s+h)-Ue(s-h))/(2*h)
    Uef = lambda x: float(Ue(x/sq)); dUef = lambda x: float(dUe(x/sq))/sq
    bl = BL(sq, Uef, dUef, xend=s1*sq, dx=float(w.get('dx_L0', 0.5)), N=int(w.get('n_bl', 70)), x0=s0*sq)
    yb = np.asarray(bl.grid.y); order = np.argsort(yb); yb = yb[order]
    N = 70; D1, xc = cheb(N); a = 4.0; ym = 40.0; b = 1+2*a/ym; yg = a*(1+xc)/(b-xc); yx = a*(b+1)/(b-xc)**2; Dg = np.diag(1/yx)@D1
    step = max(1, int(w.get('station_stride', 25))); rows = []; N_G = np.zeros(len(lamz)); sprev = None; gprev = None
    warns = list(WARN_COMMON); sep_at = None
    for x, U in list(zip(bl.xs, bl.Us))[::step]:
        s = x/sq; ue = float(Ue(s)); u = np.asarray(U)[order]; u = u/u[-1]
        ds = np.trapezoid(1-u, yb); th = np.trapezoid(u*(1-u), yb); H = ds/th
        if H > 3.5 and sep_at is None: sep_at = s; warns.append("Boundary layer near laminar separation (shape factor %.2f) at s/c = %.3f; results beyond are discarded." % (H, s)); break
        ug = np.interp(yg*ds, yb, u); u1 = Dg@ug
        dsp = ds/sq                                  # delta*/c
        Re_ds = ue*ds*sq                             # Re_delta*
        kap = -dsp/float(Rf(s)); Reth = ue*th*sq; thp = th/sq; Gth = Reth*np.sqrt(thp/float(Rf(s)))
        rot = Om*dsp/ue; rowl = []
        for k, lz in enumerate(lamz):
            lam = 2*np.pi*dsp/lz                     # in 1/delta*
            if lam > 8 or lam < 0.05: rowl.append((lz, lam, np.nan, np.nan, np.nan, np.nan, False)); continue
            G2 = abs(kap)*Re_ds**2; Gc2 = neutral_G2_profile(yg, Dg, ug, u1, lam, rot*Re_ds**2)
            gam = spatial_gamma(yg, Dg, ug, u1, Re_ds, lam, kap, rot)            # per delta*
            gam0 = spatial_gamma(yg, Dg, ug, u1, Re_ds, lam, 0.0, rot) if rot != 0 else 0.0   # Coriolis-only growth (no curvature)
            cor = bool(gam0 == gam0 and gam0 > 1e-9)
            rowl.append((lz, lam, (np.sqrt(G2/Gc2) if (Gc2 == Gc2 and not cor) else np.nan), gam, Gc2, gam0, cor))
        rows.append(dict(s=s, Ue=ue, Re_theta=Reth, H=H, G_theta=Gth, delta_star_over_c=dsp, lam=rowl))
        if sprev is not None:
            for k in range(len(lamz)):
                g0 = gprev[k]; g1 = rowl[k][3]
                if g0 == g0 and g1 == g1: N_G[k] += 0.5*(max(g0, 0)/rows[-2]['delta_star_over_c']+max(g1, 0)/dsp)*(s-sprev)
        sprev = s; gprev = [r[3] for r in rowl]
    sat = []
    sS = w.get('saturation_at_s_over_c')
    if sS is not None and rows:
        r_ = min(rows, key=lambda r: abs(r['s']-float(sS)))
        for l in r_['lam']:
            if l[2] == l[2] and l[2] > 1.0 and l[1] > 0.15:
                if l[2]**2 > 10.0:
                    sat.append(dict(m=None, s=r_['s'], lambda_z_over_c=l[0], G_over_Gc=l[2], note='not computed: G^2/Gc^2=%.0f exceeds the tested range (<=10); local nonlinear marches were verified only up to there' % l[2]**2)); continue
                try: e = saturation_estimate(r_['H'], l[1], l[2]**2)
                except Exception as ex: e = dict(m=None, note=str(ex)[:80])
                e.update(s=r_['s'], lambda_z_over_c=l[0], G_over_Gc=l[2]); sat.append(e)
    mg = marched_gain(w, lamz, Ue, Rf, sq, s0, min(s1, sep_at if sep_at else s1), bl) if w.get('non_similar_march', False) else []
    res = dict(warnings=warns, stations=rows, saturation=sat, marched=mg, lambda_z_over_c=list(lamz), N_G_local=dict(zip(map(str, lamz), N_G)), separation_s_over_c=sep_at)
    res['warnings'] += [
        "G/G_c (= sqrt of the ratio of Goertler numbers squared, i.e. G_theta/G_theta,c at the same wavelength) > 1 means locally supercritical (parallel-flow criterion).  The Goertler growth in a growing boundary layer is NOT unique: it depends on the initial (receptivity) disturbance (Hall 1983; RESULTS section 22.4 found a factor ~13 spread in amplitude for weakly supercritical G).  N_G_local (local frozen-profile growth integrated along s) is an indicator, not a transition prediction: against the non-similar march it matched within 1-6% over s/c 0.43-0.80 of the strongly curved blade example but was LOWER than the marched gain by up to a factor ~2-3 in the early, weakly supercritical part of the mild example (RESULTS 28), so it is not an upper bound.",
        "Verified building blocks: Taylor-Couette Ta_c 3389.9 vs 3390; Rayleigh-Benard analogue 1707.7618 vs 1707.762; Smith (1955) neutral values within ~10% for A>=3 (assumes his delta = delta*; 28-57% off at small A).",
        "Non-similar march (only if 'non_similar_march': true): linear boundary-region march on the actual numerical boundary layer with varying curvature; verified against the similarity march (1e-4, Ue=1) and against the local N_G. Amplitude measure is sqrt of the energy of (u,v,w); NOT an N factor for transition (no receptivity/initial amplitude).",
        "Saturation estimate (only if 'saturation_at_s_over_c' is given): Landau coefficients beta0, beta2 from nonlinear marches on a locally equivalent FROZEN Falkner-Skan profile (matched H, lambda*delta*, G^2/Gc^2; reference Re0=100; accelerating/zero gradient only; no rotation). Parametric indicator, NOT universal: A_sat is flagged valid only if A<=0.15 (the Landau form overshoots the true saturation beyond that, RESULTS 24: Landau 0.352 vs full march 0.205). No published nonlinear Goertler benchmark has been compared.",
        "Where a wavelength is flagged Coriolis-unstable the flow is unstable even without wall curvature (rotation parameter Rh = Re_delta*^2 Omega delta*/Ue above ~3, RESULTS 21.4): G/G_c is then not defined (NaN) and gamma includes the Coriolis effect.",
        "Rotation is the Coriolis effect on the 3-D streamwise-vortex problem only; 2-D TS waves are unchanged by rotation."]
    return res

def format_report(cfg, res):
    L = ["=== %s ===" % cfg.get('name', 'case'), ""]
    if 'stations' in res:
        L.append("Concave wall: s/c  Ue/Uref  Re_theta  H(=d*/th)  G_theta  | per spanwise wavelength lambda_z/c: G/Gc  gamma*delta*  ")
        lz = res['lambda_z_over_c']
        for r in res['stations']:
            L.append("  s/c=%.3f Ue=%.3f Re_th=%6.0f H=%.2f G_th=%7.3f | " % (r['s'], r['Ue'], r['Re_theta'], r['H'], r['G_theta']) + "  ".join("lz=%.3g:G/Gc=%.2f,gam=%.4f%s" % (l[0], l[2], l[3], (',gam_CorOnly=%.1e' % l[5]) if len(l) > 6 and l[6] else '') for l in r['lam']) + ('   [Coriolis-unstable without curvature at lz: %s]' % ','.join('%.3g' % l[0] for l in r['lam'] if len(l) > 6 and l[6]) if any(len(l) > 6 and l[6] for l in r['lam']) else ''))
        L.append("Integrated local N_G per lambda_z/c: " + ", ".join("%s: %.2f" % (k, v) for k, v in res['N_G_local'].items()))
    else:
        L.append("TS N crossings (s/c; first station with N >= value, so quantised to the station spacing; the N_crit line below interpolates): %s" % res.get('ts_N_crossings_s_over_c')); L.append("N_crit=%s -> transition (TS) at s/c = %s, x/c = %s" % (res.get('N_crit'), res.get('transition_s_over_c_TS'), res.get('transition_x_over_c_TS')))
        if 'crossflow_N' in res: L.append("Crossflow N crossings (s/c; first station with N >= value, quantised to the station spacing): %s" % res['crossflow_N'])
        if 'laminar_separation_s_over_c' in res: L.append("Laminar separation at s/c = %.3f" % res['laminar_separation_s_over_c'])
    for mg in res.get('marched', []):
        ss = np.array(mg['s']); L.append("Non-similar march lz/c=%.3g: ln(amplitude gain from s/c=%.3f) at s/c = " % (mg['lambda_z_over_c'], ss[0]) + ", ".join("%.2f:[%s]" % (ss[j], "/".join("%.2f" % mg['ln_amp'][i][j] for i in range(3))) for j in np.linspace(0, len(ss)-1, 6).astype(int)) + "   (three initial vortices; spread = non-uniqueness)")
    for e in res.get('saturation', []):
        L.append("Saturation (frozen FS, parametric) s/c=%.3f lz/c=%.3g G/Gc=%.2f: " % (e['s'], e['lambda_z_over_c'], e['G_over_Gc']) + (("m=%.3f beta0=%.4f beta2=%.3f A_sat=%.3f %s" % (e['m'], e['beta0'], e['beta2'], e['A_sat'], "(Landau-valid)" if e['valid'] else "(OUTSIDE Landau validity A>0.15 or undefined: do not use)")) if e.get('m') is not None else e.get('note', 'n/a')))
    L.append(""); L.append("WARNINGS:"); L += ["  - "+x for x in res['warnings']]; return "\n".join(L)

def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd')
    r = sub.add_parser('run'); r.add_argument('case'); r.add_argument('--out', default=None); sub.add_parser('selftest')
    A = ap.parse_args()
    if A.cmd == 'selftest':
        for t in ('validate_gortler.py', 'validate_lst3d.py', 'validate_swept.py', 'validate_bl.py'):
            print('>>', t, flush=True); p = subprocess.run([sys.executable, os.path.join(ROOT, 'tests', t)], cwd=ROOT, capture_output=True, text=True, env=_env()); print(p.stdout[-600:] or p.stderr[-600:])
        return
    cfg = json.load(open(A.case)); cfg['_case_dir'] = os.path.dirname(os.path.abspath(A.case)); out = A.out or os.path.join(os.getcwd(), 'wingblade_out'); os.makedirs(out, exist_ok=True)
    typ = cfg['type']
    if typ == 'turbine_blade':
        import turbine_blade as TB
        print(TB.main_run(cfg, out, os.path.abspath(__file__))); return
    if typ == 'turbine_stage':
        import turbine_stage as TS
        res = TS.run(cfg); json.dump(res, open(os.path.join(out, 'result.json'), 'w'), indent=1, default=float)
        txt = TS.report(cfg, res); open(os.path.join(out, 'report.txt'), 'w').write(txt); print(txt); return
    res = run_airfoil(cfg, out) if typ == 'airfoil' else run_concave_wall(cfg, out)
    json.dump(res, open(os.path.join(out, 'result.json'), 'w'), indent=1, default=float)
    txt = format_report(cfg, res); open(os.path.join(out, 'report.txt'), 'w').write(txt); print(txt)

if __name__ == '__main__': main()
