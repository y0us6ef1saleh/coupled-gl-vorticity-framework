"""LPSE regression tests (pre-NPSE reference point).  Run: python tests/validate_pse.py   (about 3 minutes)"""
import sys, os, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import pse, spatial, profiles as P, Grid
results = []
def check(name, ok, detail):
    results.append(ok); print(("PASS  " if ok else "FAIL  ")+name+" :: "+detail, flush=True)
Re0 = 729.; F = 1e-4
g = Grid(120, 0, 40, stretch=6); ref = spatial.spatial_mode(g, P.blasius(ymax=40), Re0, F*Re0, 0.0)
# T1 local PSE operator = independent (v,eta) spatial solver
L = pse.LPSE(Re0, F=F, N=80, mode='parallel'); a0, q0 = L.init_local(ref)
check("LPSE local eigenvalue = (v,eta) spatial solver", abs(a0-ref) < 1e-6, "|d alpha| = %.1e" % abs(a0-ref))
# T2 parallel march returns the local eigenvalue
X, AL, Q, IT = L.march(L.x0+100, 4.0, q0, a0)
check("parallel-flow LPSE march keeps alpha", abs(AL-a0).max() < 1e-12 and IT.max() <= 3, "max|d alpha| = %.1e, iterations <= %d" % (abs(AL-a0).max(), IT.max()))
# T3 normalisation iteration converges to 1e-11 in few iterations (non-parallel)
L = pse.LPSE(Re0, F=F, N=80); a1, q1 = L.init_local(ref)
X, AL, Q, IT = L.march(L.x0+80, 4.0, q1, a1, tol=1e-11)
check("normalisation iteration reaches 1e-11 (secant)", IT.max() <= 6, "iterations per step: max %d, mean %.1f" % (IT.max(), IT.mean()))
# T4 step-size independence of the growth
Ns = []
for dx in (2., 4., 8.):
    a2, q2 = L.init_local(ref); X, AL, Q, IT = L.march(L.x0+240, dx, q2, a2, keep=False); ai = -AL.imag
    Ns.append(np.sum(0.5*(ai[1:]+ai[:-1])*np.diff(X)))
check("N independent of dx = 2,4,8 (0.5%)", max(abs(np.array(Ns)/Ns[0]-1)) < 5e-3, "N = %s" % np.round(Ns, 5))
# T5 exact solution of the steady linearised equations: the x-shift of the base flow
Ls = pse.LPSE(758., omega=0.0, beta=0.0, N=80); n = Ls.nb; x = 2*Ls.x0; h = 1e-3*x
b = Ls.base(x); bp = Ls.base(x+h); bm = Ls.base(x-h)
q = np.concatenate([b['Ux'], b['Vx'], np.zeros(2*n)]).astype(complex); qx = np.concatenate([(bp['Ux']-bm['Ux'])/(2*h), (bp['Vx']-bm['Vx'])/(2*h), np.zeros(2*n)]).astype(complex)
A0, A1, A2, bb = Ls.pieces(x); r = A0@q+Ls.Bmat(0.0, bb)@qx
check("operator annihilates the x-shift solution (U_x, V_x)", abs(r[1:n-1]).max() < 1e-10 and abs(r[3*n+1:4*n-1]).max() < 1e-10, "u-momentum %.1e, continuity %.1e (scale 3e-7)" % (abs(r[1:n-1]).max(), abs(r[3*n+1:4*n-1]).max()))
n_ok = sum(results); print("\n%d/%d tests passed" % (n_ok, len(results))); sys.exit(0 if n_ok == len(results) else 1)
