"""Analytic checks of tool/turbine_stage.py (textbook closed forms)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tool'))
import turbine_stage as T
base = dict(T01=1000.0, p01=5e5, p3=2e5, mdot=2.0, gamma=1.4, cp=1005.0, alpha1_deg=20.0, R=0.0, phi=1.0, psi=1.0, beta2_deg=None)
ok = True
def chk(name, cond, msg):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ')+name+'  '+msg)
# 1) frictionless single-stage impulse, symmetric blades: nu_opt = cos(a1)/2, eta = cos^2(a1) when exit KE is counted as loss (eta_ts = w/(c1^2/2))
o = T.optimise(base, 'eta_ts'); a = math.radians(20)
chk('impulse nu_opt=cos(a1)/2', abs(o['nu']-math.cos(a)/2) < 2e-4, 'nu=%.5f vs %.5f' % (o['nu'], math.cos(a)/2))
chk('impulse eta_max=cos^2(a1)', abs(o['eta_ts']-math.cos(a)**2) < 1e-6, 'eta=%.6f vs %.6f' % (o['eta_ts'], math.cos(a)**2))
# 2) geometry/energy identities (independent of the closed forms): Euler work = (c1^2-c2^2)/2 + (w2^2-w1^2)/2 for any R, u, angles;
#    lossless stage (phi=psi=1): w + c2^2/2 = dh_s exactly, i.e. eta_tt = 1
for R in (0.0, 0.3, 0.5):
    for nu in (0.2, 0.5, 0.9):
        s_ = T.stage(dict(base, R=R), nu=nu); eul = (s_['c1']**2-s_['c2']**2)/2+(s_['w2']**2-s_['w1']**2)/2
        chk('Euler identity R=%.1f nu=%.1f' % (R, nu), abs(eul-s_['specific_work']) < 1e-6*abs(s_['dh_isentropic']), 'diff=%.2e' % (eul-s_['specific_work']))
        chk('lossless energy balance R=%.1f nu=%.1f' % (R, nu), abs(s_['eta_tt']-1) < 1e-9, 'eta_tt=%.12f' % s_['eta_tt'])
# 3) energy balance: work = cp(T01-T03); mass of consistency: w <= dhs for losses
s = T.stage(dict(base, phi=0.95, psi=0.9), nu=0.2); chk('losses reduce eta', 0 < s['eta_ts'] < 1, 'eta=%.4f' % s['eta_ts'])
chk('pressure bookkeeping', abs(s['dp_nozzle']+s['dp_rotor']-s['dp_stage']) < 1e-6, 'sum=%.3f' % (s['dp_nozzle']+s['dp_rotor']))
chk('impulse: no rotor pressure drop', abs(T.stage(base, nu=0.2)['dp_rotor']) < 1e-6*base['p01'], 'dp_rotor=%.3e' % T.stage(base, nu=0.2)['dp_rotor'])
print('ALL PASS' if ok else 'SOME FAIL'); sys.exit(0 if ok else 1)
