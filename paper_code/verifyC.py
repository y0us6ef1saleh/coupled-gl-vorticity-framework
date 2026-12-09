import numpy as np
from scipy.optimize import root, brentq
from wnl6 import expand_g
r = expand_g(0.5, [(1,1.0),(2,0.5)], 4, 24); m = r['m']; P, Q = m.P, m.Q
Rec, R2, R4, uf, phi1, psi2, psi3 = r['Rec'], r['R2'], r['R4'], r['uf'], r['phi1'], r['psi2'], r['psi3']
print(f"c=0.5 k=0.5 Rec={Rec:.6f} R2={R2:.5f} R4={R4:.5f}", flush=True)
def pack(h):
    z = np.concatenate([h[P+p, :] for p in range(1, P+1)] + [h[P, Q+1:]]); return np.concatenate([z.real, z.imag])
def unpack(x):
    n = len(x)//2; z = x[:n]+1j*x[n:]; h = np.zeros((m.np_, m.nq), complex); o = 0
    for p in range(1, P+1):
        h[P+p, :] = z[o:o+m.nq]; o += m.nq; h[P-p, :] = np.conj(z[o-m.nq:o])[::-1]
    h[P, Q+1:] = z[o:]; h[P, :Q] = np.conj(z[o:])[::-1]; return h
for d in [0.03, 0.1]:
    Re = Rec + d
    a2 = brentq(lambda s: R2*s + R4*s*s - d, 1e-12, 10); a1 = d/R2; a = np.sqrt(a2)
    def Fr(x):
        h = unpack(x); res = (m.A(Re) @ h.ravel() + m.quad(h).ravel()).reshape(m.np_, m.nq)
        z = np.concatenate([res[P+p, :] for p in range(1, P+1)] + [res[P, Q+1:]]); return np.concatenate([z.real, z.imag])
    sol = root(Fr, pack(a*phi1 + a**2*psi2 + a**3*psi3), method='lm', options={'xtol':1e-14,'ftol':1e-14})
    am = abs(np.vdot(uf, unpack(sol.x)[P+1]))
    print(f"delta={d:.2f} a^2 meas={am**2:.6f} eps3 pred={a1:.6f} ({100*(a1/am**2-1):+.2f}%) eps5 pred={a2:.6f} ({100*(a2/am**2-1):+.2f}%) resid={np.linalg.norm(Fr(sol.x)):.1e}", flush=True)
