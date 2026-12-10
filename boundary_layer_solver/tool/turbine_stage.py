"""turbine_stage.py - textbook MEANLINE model of one axial turbine stage (velocity triangles, perfect gas).
Not CFD and not coupled to the boundary-layer solver: it answers 'what blade-speed ratio, efficiency, power and pressure drop does this stage have'.

Conventions: all flow angles measured from the TANGENTIAL (blade-motion) direction (steam-turbine textbook convention); constant mean radius (u1=u2=u).
Model:  total-to-static isentropic enthalpy drop  dhs = cp*T01*(1-(p3/p01)^((g-1)/g))  (p3 = static stage-exit pressure)
        degree of reaction R: nozzle isentropic drop (1-R)*dhs, rotor isentropic drop R*dhs
        nozzle exit c1 = phi*sqrt(2(1-R)dhs);  rotor w2 = psi*sqrt(w1^2 + 2 R dhs);  outlet blade angle beta2 (default: beta1 for impulse R=0 (symmetric blades), alpha1 for R>0 (Parsons blades))
        work w = u*(c_u1 - c_u2),  power = mdot*w
        eta_ts = w/dhs (exit kinetic energy counted as a loss),  eta_tt = w/(dhs - c2^2/2) (exit kinetic energy recovered; approximation of the total-to-total drop)
        pressures: p1 (nozzle exit, isentropic-drop definition), p3 (stage exit); static drops reported for nozzle, rotor and stage.
Blade-speed ratio reported as nu = u/c1 (the textbook definition); u/c1s (ideal nozzle velocity) also given."""
import numpy as np, math

# ---------------------------------------------------------------------------------------------- steam (IAPWS-IF97 via the `iapws` package)
def _steam():
    try:
        from iapws import IAPWS97
    except ImportError as e:
        raise ImportError("fluid='steam' needs the `iapws` package (pip install iapws; it implements IAPWS-IF97). It is in requirements.txt.") from e
    return IAPWS97

def _steam_states(p, R):
    """Real-steam enthalpy drops: returns dhs (total-to-static isentropic, J/kg), p1 (nozzle-exit pressure for the isentropic nozzle drop (1-R)*dhs), h01, s01.
    Units: iapws uses MPa, K, kJ/kg."""
    from scipy.optimize import brentq
    S = _steam(); st0 = S(P=p['p01']/1e6, T=p['T01']); h01 = st0.h*1e3; s01 = st0.s
    h3s = S(P=p['p3']/1e6, s=s01).h*1e3; dhs = h01-h3s
    target = h01-(1-p.get('R', 0.0))*dhs
    f = lambda pp: S(P=pp/1e6, s=s01).h*1e3-target
    p1 = p['p3'] if p.get('R', 0.0) >= 1 else brentq(f, p['p3'], p['p01'], xtol=1.0)
    return dhs, p1, h01, s01

def _tri(u, c1, a1, R, dhs, psi, b2):
    # default outlet angle: symmetric blades (beta2=beta1) for impulse (R=0), Parsons blades (beta2=alpha1) for R>0
    ca1 = c1*math.sin(a1); cu1 = c1*math.cos(a1)
    wu1 = cu1-u; wa1 = ca1; w1 = math.hypot(wu1, wa1); b1 = math.atan2(wa1, wu1)
    w2 = psi*math.sqrt(w1*w1+2*R*dhs)
    b2 = (b1 if R == 0 else a1) if b2 is None else b2
    wu2 = -w2*math.cos(b2); wa2 = w2*math.sin(b2)
    cu2 = wu2+u; ca2 = wa2; c2 = math.hypot(cu2, ca2); a2 = math.atan2(ca2, cu2)
    return dict(c1=c1, cu1=cu1, ca1=ca1, w1=w1, beta1=b1, w2=w2, beta2=b2, cu2=cu2, ca2=ca2, c2=c2, alpha2=a2, work=u*(cu1-cu2))

def stage(p, u=None, nu=None):
    """p: dict(T01,p01,p3,mdot,gamma,cp,alpha1_deg,R,phi,psi,beta2_deg|None); give u (m/s) or nu=u/c1."""
    g = p.get('gamma', 1.3); cp = p.get('cp', 2000.0); T01 = p['T01']   # gamma, cp are unused for steam; p01 = p['p01']; p3 = p['p3']; R = p.get('R', 0.0)
    phi = p.get('phi', 1.0); psi = p.get('psi', 1.0); a1 = math.radians(p['alpha1_deg'])
    b2 = None if p.get('beta2_deg') is None else math.radians(p['beta2_deg'])
    steam = p.get('fluid', 'perfect_gas') == 'steam'
    if steam: dhs, p1_steam, h01, s01 = _steam_states(dict(p, R=R), R)
    else: dhs = cp*T01*(1-(p3/p01)**((g-1)/g))
    c1s = math.sqrt(2*(1-R)*dhs); c1 = phi*c1s
    if u is None: u = nu*c1
    t = _tri(u, c1, a1, R, dhs, psi, b2)
    work = t['work']; ex = t['c2']**2/2
    if steam: p1 = p1_steam
    else: T1s = T01-(1-R)*dhs/cp; p1 = p01*(T1s/T01)**(g/(g-1))
    out = dict(u=u, nu=u/c1, nu_ideal_nozzle=u/c1s, dh_isentropic=dhs, specific_work=work, power=p.get('mdot', 1.0)*work,
               eta_ts=work/dhs, eta_tt=work/(dhs-ex) if dhs > ex else float('nan'), exit_KE_fraction=ex/dhs,
               p1=p1, p3=p3, dp_nozzle=p01-p1, dp_rotor=p1-p3, dp_stage=p01-p3, pressure_ratio=p01/p3,
               T03=(T01-work/cp) if not steam else float('nan'), **t)
    if steam:
        S = _steam(); h2 = h01-work-ex; e = S(P=p3/1e6, h=h2/1e3)
        out.update(T_exit_static=e.T, quality_exit=e.x, h01=h01, h_exit_static=h2, T03=float(S(P=p3/1e6, h=(h01-work)/1e3).T))
    # static state at the nozzle exit (= rotor inlet): needed for the Reynolds number of the blade boundary layer
    if steam:
        e1 = _steam()(P=p1/1e6, h=(h01-t['c1']**2/2)/1e3); out['T1'] = e1.T; out['rho1'] = e1.rho
    else:
        out['T1'] = T01-t['c1']**2/(2*cp); out['rho1'] = p1/(cp*(g-1)/g*out['T1'])
    for k in ('alpha1_deg',): out[k] = p[k]
    out['beta1_deg'] = math.degrees(t['beta1']); out['beta2_deg'] = math.degrees(t['beta2']); out['alpha2_deg'] = math.degrees(t['alpha2'])
    return out

def optimise(p, which='eta_ts', n=400):
    """Blade speed u maximising the chosen efficiency (grid + golden-section refinement)."""
    f = lambda nu: stage(p, nu=nu)[which]
    nus = np.linspace(0.02, 1.6, n); v = np.array([f(x) for x in nus]); i = int(np.nanargmax(v))
    lo, hi = nus[max(i-1, 0)], nus[min(i+1, n-1)]; r = (math.sqrt(5)-1)/2
    a, b = lo, hi
    for _ in range(60):
        c = b-r*(b-a); d = a+r*(b-a)
        if f(c) > f(d): b = d
        else: a = c
    return stage(p, nu=0.5*(a+b))

def run(cfg):
    p = dict(cfg['turbine_stage']); res = {'inputs': p}
    if p.get('fluid', 'perfect_gas') == 'steam': p.setdefault('gamma', 1.3); p.setdefault('cp', 2000.0)   # unused for steam
    if 'u' in p: u = p['u']
    elif 'rpm' in p and 'd_mean' in p: u = math.pi*p['d_mean']*p['rpm']/60.0
    else: u = None
    if u is not None: res['actual'] = stage(p, u=u)
    res['optimum_eta_ts'] = optimise(p, 'eta_ts'); res['optimum_eta_tt'] = optimise(p, 'eta_tt')
    res['optimum_power'] = res['optimum_eta_ts']   # work = eta_ts*dhs, so max work == max eta_ts at fixed pressure ratio and mdot
    res['sweep'] = [dict(nu=x, eta_ts=stage(p, nu=x)['eta_ts'], eta_tt=stage(p, nu=x)['eta_tt']) for x in np.linspace(0.1, 1.2, 12)]
    steam = p.get('fluid', 'perfect_gas') == 'steam'
    res['warnings'] = (["Real steam: properties from IAPWS-IF97 through the `iapws` package (not tested in the session that wrote this code - run tests/validate_steam.py).", "The wetness fraction is computed from the static exit state; moisture losses (Baumann) are NOT modelled."] if steam else []) + ["Perfect gas, constant mean radius, one stage, no leakage/tip-clearance/disc-friction/incidence losses beyond phi and psi: efficiencies are diagram (blading) efficiencies.",
                       "For fluid='perfect_gas' (default) cp and gamma are constants; set \"fluid\":\"steam\" for IAPWS-IF97 steam properties.",
                       "phi and psi are inputs, not predictions (typical 0.92-0.98); this model is not coupled to the boundary-layer solver.",
                       "The optimum depends on the chosen eta definition: eta_ts counts exit kinetic energy as lost, eta_tt recovers it."]
    return res

def report(cfg, r):
    f = lambda d, k: d[k]
    L = ["=== %s ===" % cfg.get('name', 'turbine stage (meanline)'), ""]
    def blk(t, d):
        L.append("%s: u=%.1f m/s  u/c1=%.3f (u/c1s=%.3f)  c1=%.1f  w1=%.1f  w2=%.1f  c2=%.1f m/s  alpha1=%.1f beta1=%.1f beta2=%.1f alpha2=%.1f deg" % (t, d['u'], d['nu'], d['nu_ideal_nozzle'], d['c1'], d['w1'], d['w2'], d['c2'], d['alpha1_deg'], d['beta1_deg'], d['beta2_deg'], d['alpha2_deg']))
        L.append("    specific work %.1f kJ/kg  power %.3f kW  eta_ts %.4f  eta_tt %.4f  exit KE/dh_s %.3f" % (d['specific_work']/1e3, d['power']/1e3, d['eta_ts'], d['eta_tt'], d['exit_KE_fraction']))
        if 'quality_exit' in d: L.append("    steam exit (static): T %.1f K  dryness x %.4f  (x<1: wet, moisture losses not modelled)" % (d['T_exit_static'], d['quality_exit']))
        L.append("    pressures: p01-p1 (nozzle) %.4g  p1-p3 (rotor) %.4g  p01-p3 (stage) %.4g Pa   pressure ratio %.3f   T03 %.1f K" % (d['dp_nozzle'], d['dp_rotor'], d['dp_stage'], d['pressure_ratio'], d['T03']))
    if 'actual' in r: blk('ACTUAL operating point', r['actual'])
    blk('OPTIMUM for eta_ts (= max specific work)', r['optimum_eta_ts']); blk('OPTIMUM for eta_tt', r['optimum_eta_tt'])
    L.append("Sweep u/c1: " + "  ".join("%.2f:%.3f" % (s['nu'], s['eta_ts']) for s in r['sweep']))
    L.append(""); L.append("WARNINGS:"); L += ["  - "+x for x in r['warnings']]; return "\n".join(L)
