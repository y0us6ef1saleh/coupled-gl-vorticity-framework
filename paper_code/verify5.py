import numpy as np
from scipy.optimize import root, brentq
from wnl5 import expand
r = expand(0.5, 4, 24); m = r['m']; P, Q = m.P, m.Q
Rec, R2, R4, u, phi1, psi2, psi3 = r['Rec'], r['R2'], r['R4'], r['u'], r['phi1'], r['psi2'], r['psi3']
def pack(h):
    z = np.concatenate([h[P+p, :] for p in range(1, P+1)] + [h[P, Q+1:]])
    return np.concatenate([z.real, z.imag])
def unpack(x):
    n = len(x)//2; z = x[:n]+1j*x[n:]
    h = np.zeros((m.np_, m.nq), complex); o = 0
    for p in range(1, P+1):
        h[P+p, :] = z[o:o+m.nq]; o += m.nq
        h[P-p, :] = np.conj(z[o-m.nq:o])[::-1]
    h[P, Q+1:] = z[o:]; h[P, :Q] = np.conj(z[o:])[::-1]
    return h
for d in [0.03, 0.1, 0.3]:
    Re = Rec + d
    a2 = brentq(lambda s: R2*s + R4*s*s - d, 1e-12, 10)     # series through eps^5
    a1 = d/R2                                                # series through eps^3
    a = np.sqrt(a2)
    guess = a*phi1 + a**2*psi2 + a**3*psi3
    def Fr(x):
        h = unpack(x)
        res = (m.A(Re) @ h.ravel() + m.quad(h).ravel()).reshape(m.np_, m.nq)
        z = np.concatenate([res[P+p, :] for p in range(1, P+1)] + [res[P, Q+1:]])
        return np.concatenate([z.real, z.imag])
    sol = root(Fr, pack(guess), method='lm', options={'xtol':1e-14,'ftol':1e-14})
    h = unpack(sol.x)
    am = abs(np.vdot(u, h[P+1]))
    print(f"delta={d:.2f}  a^2 meas={am**2:.6f}  eps^3 pred={a1:.6f} (err {100*(a1/am**2-1):+.2f}%)  eps^5 pred={a2:.6f} (err {100*(a2/am**2-1):+.2f}%)  resid={np.linalg.norm(Fr(sol.x)):.1e}", flush=True)
