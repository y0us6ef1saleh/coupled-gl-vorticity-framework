"""Steam path of tool/turbine_stage.py.
(A) plumbing test with a STUB 'iapws' that is really a perfect gas: the steam code path must reproduce the perfect-gas path (runs always).
(B) real IAPWS-IF97 test, only if the `iapws` package is installed: reference values recalled from IAPWS-IF97 Table 15 (region 2)
    -- NOT checked against the official table in the session that wrote this; if one fails, check the table before blaming the code.
Run: python tests/validate_steam.py"""
import sys, os, math, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tool'))
ok = True
def chk(n, c, m=''):
    global ok; ok &= bool(c); print(('PASS ' if c else 'FAIL ')+n+'  '+m)
real = None
try:
    import iapws; real = iapws
except ImportError: pass
g, cp = 1.3, 1900.0; Rg = cp*(g-1)/g
class Fake:   # perfect gas with the IAPWS97 call signature (MPa, K, kJ/kg, kJ/kg/K)
    def __init__(self, P=None, T=None, s=None, h=None):
        if T is not None and s is None and h is None: s_ = cp*math.log(T/300.0)-Rg*math.log(P*1e6/1e5); h_ = cp*T
        elif s is not None: T = 300.0*math.exp((s*1e3+Rg*math.log(P*1e6/1e5))/cp); h_ = cp*T; s_ = s*1e3
        else: T = h*1e3/cp; h_ = h*1e3; s_ = cp*math.log(T/300.0)-Rg*math.log(P*1e6/1e5)
        self.T, self.h, self.s, self.x = T, h_/1e3, s_/1e3, 1.0; self.rho = P*1e6/(Rg*T)
sys.modules['iapws'] = types.SimpleNamespace(IAPWS97=Fake)
import turbine_stage as TS
base = dict(T01=800.0, p01=1.0e6, p3=2.0e5, mdot=3.0, gamma=g, cp=cp, alpha1_deg=20.0, R=0.4, phi=0.95, psi=0.9)
for R in (0.0, 0.4):
    a = TS.stage(dict(base, R=R), nu=0.5); b = TS.stage(dict(base, R=R, fluid='steam'), nu=0.5)
    for k in ('dh_isentropic', 'specific_work', 'p1', 'dp_nozzle', 'eta_ts'):
        chk('stub-steam == perfect gas, R=%.1f %s' % (R, k), abs(a[k]-b[k]) <= 1e-6*abs(a[k])+1e-9, '%.8g vs %.8g' % (a[k], b[k]))
if real is not None:
    sys.modules['iapws'] = real; import importlib; importlib.reload(TS); from iapws import IAPWS97
    for (T, P, h, s) in [(300, 0.0035, 2549.91145, 8.52238967), (700, 0.0035, 3335.68375, 10.1749996), (700, 30.0, 2631.49474, 5.17540298)]:
        w = IAPWS97(T=T, P=P); chk('IF97 region 2 T=%g P=%g' % (T, P), abs(w.h-h) < 5e-3*max(1, h/1e3) and abs(w.s-s) < 5e-3, 'h=%.4f (%.4f) s=%.6f (%.6f)' % (w.h, h, w.s, s))
    r = TS.stage(dict(T01=773.15, p01=4e6, p3=1e5, mdot=1.0, alpha1_deg=18.0, R=0.0, phi=0.97, psi=0.9, fluid='steam'), nu=0.45)
    chk('real steam stage runs, 0<eta<1, exit state sane', 0 < r['eta_ts'] < 1 and 0.7 < r['quality_exit'] <= 1.0, 'eta=%.3f x=%.3f T_exit=%.1f' % (r['eta_ts'], r['quality_exit'], r['T_exit_static']))
else:
    print('SKIP (B): `iapws` not installed here (pip install iapws)')
print('ALL PASS' if ok else 'SOME FAIL'); sys.exit(0 if ok else 1)
