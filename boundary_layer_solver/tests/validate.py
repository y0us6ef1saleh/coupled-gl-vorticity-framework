"""Validation suite.  Run:  python tests/validate.py [--quick]     (about 5-8 minutes; --quick skips the slow tests)"""
import sys, os, time, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, linear as Lin, Grid, Solver, default_modes, diagnostics as Dg
quick = '--quick' in sys.argv
only_reg = '--regression-only' in sys.argv
results = []
def check(name, ok, detail):
    results.append((name, ok, detail)); print(("PASS  " if ok else "FAIL  ") + name + " :: " + detail, flush=True)

bl = P.blasius(ymax=40)
# 1. Blasius profile
check("Blasius shape factor H = 2.59110", abs(bl.info['H']-2.59110) < 2e-5, "H=%.5f" % bl.info['H'])
check("Blasius f''(0) = 0.46960 (eta=y sqrt(U/(nu x)) scaling used here: f'''+f f''=0)", abs(bl.info['fpp0']-0.46960) < 2e-5, "%.6f" % bl.info['fpp0'])
# 2. critical Reynolds number
g = Grid(100, 0, 30)
R, al = Lin.critical_reynolds(g, bl, 450, 650)
check("Blasius critical Re_delta* (literature ~519.4)", abs(R-519.4) < 1.0 and abs(al-0.304) < 0.005, "Re_c=%.2f alpha_c=%.4f" % (R, al))
g2 = Grid(160, 0, 40); R2, al2 = Lin.critical_reynolds(g2, bl, 450, 650)
check("critical Re converged in N and domain height", abs(R2-R) < 0.1, "N=100,Y=30: %.3f ; N=160,Y=40: %.3f" % (R, R2))
# 3. Squire
th = np.deg2rad(45.); k = 0.25
l2 = Lin.eigenvector_v_eta(g, bl, 1000*np.cos(th), k, 0.0)[0]; l3 = Lin.eigenvector_v_eta(g, bl, 1000., k*np.cos(th), k*np.sin(th))[0]
check("Squire equivalence of the oblique operator", abs(l3-np.cos(th)*l2) < 1e-9, "|lam3D - cos(th) lam2D| = %.1e" % abs(l3-np.cos(th)*l2))
# 3b. spatial theory
from blsolver import spatial as Sp
lam = Lin.most_unstable(g, bl, R, al)[0]; om = (1j*lam).real
asp = Sp.spatial_mode(g, bl, R, om, 0.0)
check("spatial = temporal at the neutral point", abs(asp.real-al) < 1e-4 and abs(asp.imag) < 1e-5, "alpha %.5f %+.1e i vs temporal %.5f" % (asp.real, asp.imag, al))
w = Sp.temporal_omega(g, bl, 1000., 0.25); gu = Sp.gaster_guess(g, bl, 1000., w.real); ex = Sp.spatial_mode(g, bl, 1000., w.real, 0.0, gu)
check("Gaster transformation vs exact spatial eigenvalue (Re=1000)", abs(gu.imag/ex.imag-1) < 0.02, "alpha_i Gaster %.4e exact %.4e" % (gu.imag, ex.imag))
# 4. tabulated profile
y = np.linspace(0, 14, 150); tp = P.from_table(y, bl(y)[0], ymax=30, noise=1e-7)
ex = Lin.most_unstable(g, bl, 1000, 0.2676)[0].real; tb = Lin.most_unstable(g, tp, 1000, 0.2676)[0].real
check("tabulated (150 points) Blasius profile reproduces growth rate", abs(tb/ex-1) < 1e-3, "rel err %.1e" % abs(tb/ex-1))
# 5. linear time stepping vs eigenvalue
sol = Solver.from_squire(bl.with_domain(30), 1000., 0.2676, 45., default_modes(2, 6), N=100, dt=0.05)
rec = sol.run(200, 1e-7, ystar=2.0, verbose=False)
ts = np.array([r[0] for r in rec]); a = np.array([abs(sol.amp(r[2])) for r in rec]); sl = np.polyfit(ts[5:], np.log(a[5:]), 1)[0]
check("time stepper reproduces the linear eigenvalue", abs(sl/sol.lam0.real-1) < 5e-4, "measured %.5e eigen %.5e rel %.1e" % (sl, sol.lam0.real, sl/sol.lam0.real-1))
# 6. nonlinear term independent check
sol = Solver.from_squire(bl.with_domain(30), 1000., 0.2676, 45., default_modes(2, 6), N=160, dt=0.05)
rec = sol.run(150, 1e-3, ystar=2.0, verbose=False); t, dU, V, E = rec[-1]
rel, dh, tr = Dg.nonlinear_check(sol, dU, V, E)
check("nonlinear term: rotational vs convective form (N=160)", rel < 5e-4 and dh < 1e-15 and abs(tr) < 1e-12, "rel diff %.1e, mean forcing %.1e, energy transfer %.1e" % (rel, dh, tr))
# 7. convergence
ref = dict(v11=abs(sol.amp(V)), v02=abs(sol.amp(V, (0, 2))))
sol2 = Solver.from_squire(bl.with_domain(40), 1000., 0.2676, 45., default_modes(2, 6), N=180, y1=40, dt=0.05, stretch=12.0)
rec2 = sol2.run(150, 1e-3, ystar=2.0, verbose=False); V2 = rec2[-1][2]
d1 = abs(abs(sol2.amp(V2))/ref['v11']-1); d2 = abs(abs(sol2.amp(V2, (0, 2)))/ref['v02']-1)
check("convergence: (N=160,Y=30) vs (N=180,Y=40,stretched)", d1 < 1e-4 and d2 < 1e-4, "v11 %.1e v02 %.1e" % (d1, d2))
if not quick:
    # 8. regression against the original channel code (numbers produced by ts3d.py, N=64, 45 deg, Re=9500, a0=3e-4, t=200)
    K0 = 1.02056; a3, b3 = K0*np.cos(np.pi/4), K0*np.sin(np.pi/4)
    modes = [(n, m) for n in range(3) for m in range(7) if (n, m) != (0, 0) and (n+m) % 2 == 0]
    cs = Solver(P.channel(), 9500., a3, b3, modes, N=64, dt=0.05)
    rc = cs.run(200, 3e-4, ystar=float(np.cos(21*np.pi/64)), eta_zero=True, verbose=False); t, dU, V, E = rc[-1]
    refv = {(1, 1): 3.620364e-04, (0, 2): 1.827887e-04, (1, 3): 3.248473e-05, (2, 0): 1.170834e-06, (2, 2): 2.022915e-06}
    err = max(abs(abs(V[m][43])/v-1) for m, v in refv.items())
    check("channel regression against the original code (5 modes, t=200)", err < 1e-5 and abs(abs(dU).max()-2.5372e-3) < 1e-6, "max rel diff %.1e ; max|dU| %.4e (old 2.5372e-03)" % (err, abs(dU).max()))
if not quick:
    # 9. direct nonlinear term in the channel: the paper reports nu_nl = 0.4-5% of dlam_full at 45 deg
    cs2 = Solver(P.channel(), 9500., a3, b3, default_modes(2, 8), N=64, dt=0.05)
    r2 = cs2.run(200, 2e-4, ystar=float(np.cos(21*np.pi/64)), eta_zero=True, record_every=200, verbose=False); t, dU, V, E = r2[-1]
    bb = Dg.growth_budget(cs2, dU, V, E, pert=((1, 1), (1, 3), (1, 5), (1, 7)))
    nn = Dg.nonlinear_remainder(cs2, dU, V, E, pert=((1, 1), (1, 3), (1, 5), (1, 7)), target_im=bb['omega_full'])
    ratio = abs(nn['nu_nl']/bb['dfull'])
    check("channel: direct nonlinear term / dlam_full inside the paper's 0.4-5% range (t=200)", 0.004 < ratio < 0.05, "nu_nl %.2e, dlam_full %.2e, ratio %.1f%%" % (nn['nu_nl'], bb['dfull'], 100*ratio))
n = sum(r[1] for r in results); print("\n%d/%d tests passed" % (n, len(results)))
sys.exit(0 if n == len(results) else 1)
