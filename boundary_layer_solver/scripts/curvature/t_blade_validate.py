"""Validation of MarchBL: Ue=1 (Blasius) with constant R must equal the established similarity march (March, Blasius branch) for the same physical problem."""
import sys; sys.path.insert(0, '.')
import numpy as np
from blsolver.bl import BL
from blsolver.gortler_march import March, march
from blsolver.gortler_blade import MarchBL, march_blade, initial_vortex
Rec = 5e5; sq = np.sqrt(Rec); s0, s1, R, lz = 0.05, 0.5, 3.0, 0.01
bl = BL(sq, lambda x: 1.0, lambda x: 0.0, xend=s1*sq, dx=0.5, N=70, x0=s0*sq)
mb = MarchBL(bl, N=70); lam_b = 2*np.pi/(sq*lz); kb = -1.0/(sq*R)
q0 = initial_vortex(mb, lam_b)
xs, E, um, q = march_blade(mb, sq, lam_b, lambda xi: kb, s0, s1, 0.002, q0, every=5)
# similarity march in its own units: L = L' sqrt(s0), Re0 = sq sqrt(s0), xi = s/s0
f = np.sqrt(s0); m = March(N=70); lam_m = lam_b*f; km = kb*f; Re0 = sq*f
q0m = initial_vortex(mb, lam_b)       # same shape in y/L' ; convert grid: use own initial in L units with the same y-profile scaled
q0m = initial_vortex(m, lam_m, y0=2.5/f, p=2)    # y' = y/f -> same physical shape
xm, Em, umm, qm = march(m, Re0, lam_m, km, 1.0, s1/s0, 0.002/s0, q0=q0m, every=5)
a = np.log(np.sqrt(E)/np.sqrt(E[0])); b = np.log(np.sqrt(Em)/np.sqrt(Em[0]))
for t in (0.1, 0.2, 0.3, 0.5):
    i = np.argmin(abs(xs-t)); j = np.argmin(abs(xm*s0-t)); print('s=%.2f  MarchBL ln gain %.4f  similarity march %.4f' % (t, a[i], b[j]))
