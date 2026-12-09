"""Independent check of the closed 2D formulas (Kolmogorov flow U=sin y, wavenumber k):
   Re_c(k), kappa(Re_c), sigma' = ds/dRe at Re_c, R2 = kappa Re_c^2, R4 = 2 kappa^2 Re_c^3, beta0 = sigma' R2, eta = sigma' R4.
   Run from a folder containing wnl6.py, wnl5.py, floq3d.py:   python closed2d_table.py"""
import numpy as np
from scipy.optimize import brentq
from wnl6 import KolmG
def make(k):
    m = KolmG(k, [(1, 1.0)], 1, 24); idx = m.sector(1)
    def mode(R):
        A = m.A(R)[np.ix_(idx, idx)]; w, V = np.linalg.eig(A); j = np.argmax(w.real); v = V[:, j]
        phi = np.zeros((m.np_, m.nq), complex); phi[m.P+1] = v; phi[m.P-1] = np.conj(v)[::-1]
        u = m.phys(1j*m.q[None, :]*phi).real; vv = m.phys(-1j*m.kx[:, None]*phi).real
        phi *= 1/np.max(np.sqrt(u**2+vv**2))
        vp = m.phys(-1j*m.kx[:, None]*phi).real; wp = m.phys(m.K2*phi).real
        Phi = np.fft.fft(np.mean(vp*wp, axis=0))/vp.shape[1]
        return w[j].real, 2*Phi[1].imag
    return mode
print(" k    Rc     kappa    R2       R4      sigma'   beta0    eta")
for k in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    mode = make(k)
    Rc = brentq(lambda R: mode(R)[0], 0.5, 12.0, xtol=1e-10)
    kap = mode(Rc)[1]; h = 1e-3*Rc
    sp = (mode(Rc+h)[0]-mode(Rc-h)[0])/(2*h)
    R2 = kap*Rc**2; R4 = 2*kap**2*Rc**3
    print(f"{k:.1f} {Rc:6.3f} {kap:8.4f} {R2:7.3f} {R4:7.3f} {sp:8.4f} {sp*R2:7.4f} {sp*R4:7.4f}")
    if k == 0.5:
        print("   k=0.5: peak |A|^2 = 1/(4 kappa Rc) =", 1/(4*kap*Rc), " -> A_max =", (1/(4*kap*Rc))**0.5, " at Re = 2Rc =", 2*Rc)
