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
    g = p['gamma']; cp = p['cp']; T01 = p['T01']; p01 = p['p01']; p3 = p['p3']; R = p.get('R', 0.0)
    phi = p.get('phi', 1.0); psi = p.get('psi', 1.0); a1 = math.radians(p['alpha1_deg'])
    b2 = None if p.get('beta2_deg') is None else math.radians(p['beta2_deg'])
    dhs = cp*T01*(1-(p3/p01)**((g-1)/g))
    c1s = math.sqrt(2*(1-R)*dhs); c1 = phi*c1s
    if u is None: u = nu*c1
    t = _tri(u, c1, a1, R, dhs, psi, b2)
    work = t['work']; ex = t['c2']**2/2
    T1s = T01-(1-R)*dhs/cp; p1 = p01*(T1s/T01)**(g/(g-1))
    out = dict(u=u, nu=u/c1, nu_ideal_nozzle=u/c1s, dh_isentropic=dhs, specific_work=work, power=p.get('mdot', 1.0)*work,
               eta_ts=work/dhs, eta_tt=work/(dhs-ex) if dhs > ex else float('nan'), exit_KE_fraction=ex/dhs,
               p1=p1, p3=p3, dp_nozzle=p01-p1, dp_rotor=p1-p3, dp_stage=p01-p3, pressure_ratio=p01/p3,
               T03=T01-work/cp, **t)
    for k in ('alpha1_deg',): out[k] = p[k]
    out['beta1_deg'] = math.degrees(t['beta1']); out['beta2_deg'] = math.degrees(t['beta2']); out['alpha2_deg'] = math.degrees(t['alpha2'])
    return out

def optimise(p, which='eta_ts', n=400):
    """Blade speed u maximising the chosen efficiency (grid + golden-section refinement)."""
    g = p['gamma']; cp = p['cp']; dhs = cp*p['T01']*(1-(p['p3']/p['p01'])**((g-1)/g))
    c1 = p.get('phi', 1.0)*math.sqrt(2*(1-p.get('R', 0.0))*dhs)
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
    if 'u' in p: u = p['u']
    elif 'rpm' in p and 'd_mean' in p: u = math.pi*p['d_mean']*p['rpm']/60.0
    else: u = None
    if u is not None: res['actual'] = stage(p, u=u)
    res['optimum_eta_ts'] = optimise(p, 'eta_ts'); res['optimum_eta_tt'] = optimise(p, 'eta_tt')
    res['optimum_power'] = res['optimum_eta_ts']   # work = eta_ts*dhs, so max work == max eta_ts at fixed pressure ratio and mdot
    res['sweep'] = [dict(nu=x, eta_ts=stage(p, nu=x)['eta_ts'], eta_tt=stage(p, nu=x)['eta_tt']) for x in np.linspace(0.1, 1.2, 12)]
    res['warnings'] = ["Perfect gas, constant mean radius, one stage, no leakage/tip-clearance/disc-friction/incidence losses beyond phi and psi: efficiencies are diagram (blading) efficiencies.",
                       "For steam, supply cp and gamma as effective values over the expansion or the isentropic enthalpy drop will be off; no steam tables are used.",
                       "phi and psi are inputs, not predictions (typical 0.92-0.98); this model is not coupled to the boundary-layer solver.",
                       "The optimum depends on the chosen eta definition: eta_ts counts exit kinetic energy as lost, eta_tt recovers it."]
    return res

def report(cfg, r):
    f = lambda d, k: d[k]
    L = ["=== %s ===" % cfg.get('name', 'turbine stage (meanline)'), ""]
    def blk(t, d):
        L.append("%s: u=%.1f m/s  u/c1=%.3f (u/c1s=%.3f)  c1=%.1f  w1=%.1f  w2=%.1f  c2=%.1f m/s  alpha1=%.1f beta1=%.1f beta2=%.1f alpha2=%.1f deg" % (t, d['u'], d['nu'], d['nu_ideal_nozzle'], d['c1'], d['w1'], d['w2'], d['c2'], d['alpha1_deg'], d['beta1_deg'], d['beta2_deg'], d['alpha2_deg']))
        L.append("    specific work %.1f kJ/kg  power %.3f kW  eta_ts %.4f  eta_tt %.4f  exit KE/dh_s %.3f" % (d['specific_work']/1e3, d['power']/1e3, d['eta_ts'], d['eta_tt'], d['exit_KE_fraction']))
        L.append("    pressures: p01-p1 (nozzle) %.4g  p1-p3 (rotor) %.4g  p01-p3 (stage) %.4g Pa   pressure ratio %.3f   T03 %.1f K" % (d['dp_nozzle'], d['dp_rotor'], d['dp_stage'], d['pressure_ratio'], d['T03']))
    if 'actual' in r: blk('ACTUAL operating point', r['actual'])
    blk('OPTIMUM for eta_ts (= max specific work)', r['optimum_eta_ts']); blk('OPTIMUM for eta_tt', r['optimum_eta_tt'])
    L.append("Sweep u/c1: " + "  ".join("%.2f:%.3f" % (s['nu'], s['eta_ts']) for s in r['sweep']))
    L.append(""); L.append("WARNINGS:"); L += ["  - "+x for x in r['warnings']]; return "\n".join(L)
