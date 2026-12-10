"""turbine_blade.py - blade-row boundary-layer analysis driven by a turbine-stage operating point.

stage (turbine_stage.py)  ->  flow angles + velocities of the row ->  cascade potential flow on a blade (cascade.py; generated circular-arc blade
OR user-supplied coordinates)  ->  Ue(s), curvature on both surfaces  ->  boundary-layer tools:
   pressure (concave) side : Goertler indicator (case type concave_wall, Ue(s) and R(s) tables from the cascade)
   suction  (convex)  side : TS e^N (airfoil pipeline in surface-speed-table mode), N_crit from Mack's correlation for the free-stream turbulence Tu
Rows: 'rotor' (relative frame, w1 -> w2) or 'nozzle' (stator, axial inlet assumed, c0 -> c1).
Everything is INCOMPRESSIBLE potential flow + laminar boundary layers: see WARNINGS in the report."""
import sys, os, math, json, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cascade as CS, turbine_stage as TS

def row_angles(A, row, u=None):
    """flow angles from AXIAL (deg, positive towards +y = direction of blade motion) and speeds of the row.  A = turbine_stage.stage() output."""
    if row == 'rotor':
        u = A['u']; wu1 = A['cu1']-u; wa1 = A['ca1']; wu2 = A['cu2']-u; wa2 = A['ca2']
        return dict(a_in=math.degrees(math.atan2(wu1, wa1)), a_out=math.degrees(math.atan2(wu2, wa2)), V1=A['w1'], V2=A['w2'], ca1=wa1, ca2=wa2)
    if row == 'nozzle':
        a_out = math.degrees(math.atan2(A['cu1'], A['ca1'])); c0 = A['ca1']   # axial inlet assumed: c0 = axial velocity
        return dict(a_in=0.0, a_out=a_out, V1=c0, V2=A['c1'], ca1=A['ca1'], ca2=A['ca1'])
    raise ValueError(row)

def sound_speed(p, A):
    g = p['gamma']; cp = p['cp']; return math.sqrt(g*(cp*(g-1)/g)*A['T1'])

def mack_Ncrit(Tu):
    """Mack (1977): N_crit = -8.43 - 2.4 ln(Tu), Tu = free-stream turbulence intensity as a FRACTION (valid roughly 0.001<Tu<0.03; Tu=0.001 -> 8.15)."""
    return -8.43-2.4*math.log(Tu)

def surface_tables(S, side, n=400, smooth=0.03):
    """smoothed Ue(s) and concave-positive curvature on a dense uniform grid of one side (dict from cascade.surfaces)"""
    q = S[side]; s = q['s']; ok = np.r_[True, np.diff(s) > 1e-9]; s = s[ok]; U = q['Ue'][ok]; k = q['kappa'][ok]
    sg = np.linspace(0, s[-1]*0.995, n); Ug = np.interp(sg, s, U); kg = np.interp(sg, s, k)
    w = max(3, int(smooth/(sg[1]-sg[0]))) | 1; ker = np.ones(w)/w
    pad = lambda a: np.r_[np.full(w//2, a[0]), a, np.full(w//2, a[-1])]
    return sg, np.convolve(pad(Ug), ker, 'valid'), np.convolve(pad(kg), ker, 'valid')

def run(cfg, outdir):
    outdir = os.path.abspath(outdir)
    from math import radians
    p = dict(cfg['turbine_stage']); b = dict(cfg['blade']); os.makedirs(outdir, exist_ok=True)
    res = TS.run({'turbine_stage': p}); A = res['actual'] if 'actual' in res else res['optimum_eta_ts']
    row = b.get('row', 'rotor'); ang = row_angles(A, row); gap = float(b.get('pitch_to_chord', 0.7)); chord = float(b['chord']); mu = float(b['mu'])
    out = {'stage': A, 'row': row, 'angles': ang, 'warnings': [], 'cases': []}
    # --- geometry and potential flow
    if b.get('coords_file'):
        X, Y = CS.PN.load_coords(b['coords_file']); stag = float(b['stagger_deg']); geomtxt = 'user coordinates %s, stagger %.1f deg, pitch/chord %.3f' % (b['coords_file'], stag, gap)
        r = CS.cascade_flow(X, Y, gap, stag, inlet_angle_deg=ang['a_in'])
        out['geometry'] = dict(source='coordinates', stagger_deg=stag)
    else:
        d = CS.design_cascade(ang['a_in'], ang['a_out'], gap, float(b.get('thickness', 0.10)))
        X, Y, stag = d['X'], d['Y'], d['stagger_deg']; r = CS.cascade_flow(X, Y, gap, stag, inlet_angle_deg=ang['a_in'])
        geomtxt = 'generated circular-arc blade: camber %.1f deg, stagger %.1f deg, thickness %.2f, pitch/chord %.3f' % (d['camber_deg'], d['stagger_deg'], float(b.get('thickness', 0.10)), gap)
        out['geometry'] = dict(source='generated', camber_deg=d['camber_deg'], stagger_deg=stag)
        np.savetxt(os.path.join(outdir, 'blade_coordinates.csv'), np.c_[X, Y], delimiter=',', header='x_over_c,y_over_c')
    out['cascade'] = dict(inlet_deg=r['inlet_angle_deg'], outlet_deg=r['outlet_angle_deg'], V2_over_V1=r['V2_over_V1'], stage_V2_over_V1=ang['V2']/ang['V1'], target_outlet_deg=ang['a_out'])
    S = CS.surfaces(r)
    rho1 = A['rho1']; Re_c = rho1*ang['V1']*chord/mu; out['Re_c'] = Re_c
    a1 = sound_speed(p, A) if p.get('fluid', 'perfect_gas') != 'steam' else float('nan')
    out['Mach'] = dict(M_in=ang['V1']/a1 if a1 == a1 else None, M_out_stage=ang['V2']/a1 if a1 == a1 else None)
    # rotation: machine axis = axial direction e_x; components in the blade-surface frame (s tangent, n normal), spanwise (radial) component = 0
    Om = 2*math.pi*float(p.get('rpm', 0.0))/60.0 if row == 'rotor' else 0.0
    out['rotation'] = dict(Omega_rad_s=Om, Omega_c_over_V1=Om*chord/ang['V1'])
    pr, su = S['pressure'], S['suction']
    # --- pressure side: Goertler indicator
    sg, Ug, kg = surface_tables(S, pr)
    kc = np.maximum(kg, 0.05)          # convex / nearly flat portions treated as R = 20 c (no stabilising convex curvature is modelled)
    ptab = np.c_[sg, Ug]; rtab = np.c_[sg, 1.0/kc]
    # start where the (assumed Falkner-Skan) starting profile exists: local pressure-gradient parameter m = s U'/U > -0.05, concave (kappa>0.3), U' >= 0.
    dU = np.gradient(Ug, sg); m_loc = sg*dU/np.maximum(Ug, 1e-9); okk = (m_loc > -0.05) & (kg > 0.3) & (dU >= 0) & (sg > 0.02)
    s_start = float(sg[np.argmax(okk)]) if np.any(okk) else 0.05
    out['pressure_side_start'] = dict(s_start=s_start, region_skipped='s/c < %.3f (leading-edge region: adverse gradient or convex; no boundary-layer analysis there)' % s_start)
    wall = {'Re_c': float(Re_c), 'Ue': ptab.tolist(), 'R_over_c': rtab.tolist(), 'rotation_Omega_c_over_Uref': 0.0, 's_start': max(0.01, s_start), 's_end': float(0.95*sg[-1]),
            'wavelengths_over_c': [0.004, 0.008, 0.016, 0.032], 'station_stride': 40, 'non_similar_march': False}
    out['cases'].append(dict(name='pressure side (concave): Goertler indicator', type='concave_wall', concave_wall=wall))
    # --- suction side: TS e^N
    ss, Us, ks = surface_tables(S, su)
    np.savetxt(os.path.join(outdir, 'suction_ue.csv'), np.c_[ss, Us], delimiter=',', header='s_over_c,Ue_over_Uref', comments='')
    Tu = float(b.get('Tu', 0.01)); Nc = mack_Ncrit(Tu); out['N_crit'] = Nc
    out['cases'].append(dict(name='suction side: TS e^N', type='airfoil', airfoil=dict(ue_file=os.path.join(outdir, 'suction_ue.csv'), alpha_deg=0.0, Re_c=float(Re_c), sweep_deg=0.0, N_crit=Nc, resolution=b.get('resolution', 'fast'))))
    out['sides'] = dict(pressure=dict(peak_Ue=float(Ug.max()), s_peak=float(sg[Ug.argmax()]), max_concave_curvature=float(kg.max()), s_length=float(sg[-1])),
                        suction=dict(peak_Ue=float(Us.max()), s_peak=float(ss[Us.argmax()]), s_length=float(ss[-1])))
    out['geometry_text'] = geomtxt
    out['warnings'] = [
        "Incompressible potential flow in the blade-to-blade plane; no density change, no shocks: Mach number (in) = %s. Meanline w2/w1 = %.3f versus cascade %.3f (the difference is the compressibility/axial-velocity change the cascade model does not have)." % (('%.2f' % out['Mach']['M_in']) if out['Mach']['M_in'] else 'n/a (steam)', ang['V2']/ang['V1'], r['V2_over_V1']),
        "Blade shape: %s. Not an optimised or real blade; the generated blade is a circular-arc camber line with NACA-00xx thickness whose potential-flow Kutta turning equals the meanline turning." % geomtxt,
        "Rotation: the solver's Coriolis term is for rotation about the SPANWISE axis. The machine axis (axial) has zero spanwise component, so that term is 0 here; the components along the surface tangent/normal are NOT modelled. Omega*c/V1 = %.3f." % out['rotation']['Omega_c_over_V1'],
        "Suction side: TS e^N with N_crit = %.2f from Mack's correlation for Tu = %.3f%%. Turbine blades at Tu above ~1-2%% often transition by the BYPASS route, which is not in this model (Mack's N_crit loses meaning there). Transition is NOT predicted for the pressure side (Goertler is an indicator only, no published nonlinear benchmark)." % (Nc, 100*Tu),
        "Pressure side: convex or nearly flat stretches use R = 20 c (curvature clipped); the turbulent boundary layer after transition is not modelled; laminar separation, if flagged in a sub-report, invalidates results downstream of it.",
        "Not validated against any measured turbine-blade data.",
    ]
    json.dump(out, open(os.path.join(outdir, 'derived.json'), 'w'), indent=1, default=float)
    return out

def format_report(out, subreports):
    L = ["=== turbine blade row analysis (%s) ===" % out['row'], "geometry: " + out['geometry_text'],
         "row angles from axial (deg): in %.1f, out %.1f ; speeds V1 %.1f, V2 %.1f m/s ; Re_c = %.3e" % (out['angles']['a_in'], out['angles']['a_out'], out['angles']['V1'], out['angles']['V2'], out['Re_c']),
         "cascade potential flow: outlet %.2f deg (target %.2f), V2/V1 %.3f (meanline %.3f)" % (out['cascade']['outlet_deg'], out['cascade']['target_outlet_deg'], out['cascade']['V2_over_V1'], out['cascade']['stage_V2_over_V1']),
         "surfaces: pressure peak Ue/V1 %.2f at s/c %.2f (max concave curvature %.2f); suction peak Ue/V1 %.2f at s/c %.2f" % (out['sides']['pressure']['peak_Ue'], out['sides']['pressure']['s_peak'], out['sides']['pressure']['max_concave_curvature'], out['sides']['suction']['peak_Ue'], out['sides']['suction']['s_peak']),
         "rotation: Omega c/V1 = %.3f (not applied; see warnings)" % out['rotation']['Omega_c_over_V1'],
         "pressure side analysed from s/c = %.3f on (%s)" % (out['pressure_side_start']['s_start'], out['pressure_side_start']['region_skipped']), ""]
    for nm, t in subreports: L += ["--- " + nm + " ---", t, ""]
    L += ["WARNINGS (blade-row coupling):"] + ["  - " + w for w in out['warnings']]; return "\n".join(L)

def main_run(cfg, outdir, wingblade_py):
    outdir = os.path.abspath(outdir)
    out = run(cfg, outdir); subs = []
    for i, case in enumerate(out['cases']):
        sub = os.path.join(outdir, 'case%d' % i); os.makedirs(sub, exist_ok=True); cj = os.path.join(sub, 'case.json'); json.dump(case, open(cj, 'w'))
        env = os.environ.copy()
        p = subprocess.run([sys.executable, wingblade_py, 'run', cj, '--out', os.path.join(sub, 'out')], capture_output=True, text=True, cwd=sub, env=env)
        rp = os.path.join(sub, 'out', 'report.txt')
        subs.append((case['name'], open(rp).read() if os.path.isfile(rp) else ('FAILED (exit %d):\n' % p.returncode + (p.stdout+p.stderr)[-1500:])))
    txt = format_report(out, subs); open(os.path.join(outdir, 'report.txt'), 'w').write(txt)
    json.dump(out, open(os.path.join(outdir, 'result.json'), 'w'), indent=1, default=float); return txt
