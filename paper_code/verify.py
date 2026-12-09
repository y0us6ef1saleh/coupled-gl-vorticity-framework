import numpy as np
from scipy.optimize import root
from wnl import *

k = 0.5
m, Rec, phi1, psi2, out, amp = wnl(k)
R2 = out['total'].real
print(f"Re_c={Rec:.6f}  R2={R2:.5f}")
P, Q = m.P, m.Q

def pack(h):
    parts = [h[P+p, :] for p in range(1, P+1)] + [h[P, Q+1:]]
    z = np.concatenate(parts)
    return np.concatenate([z.real, z.imag])
def unpack(x):
    n = len(x)//2; z = x[:n] + 1j*x[n:]
    h = np.zeros((m.np_, m.nq), complex)
    o = 0
    for p in range(1, P+1):
        h[P+p, :] = z[o:o+m.nq]; o += m.nq
        h[P-p, :] = np.conj(z[o-m.nq:o])[::-1]
    h[P, Q+1:] = z[o:]
    h[P, :Q] = np.conj(z[o:])[::-1]
    return h

def fund_amp(h):
    f = np.zeros_like(h); f[P+1] = h[P+1]; f[P-1] = h[P-1]
    u = m.phys(1j*m.q[None,:]*f).real; v = m.phys(-1j*m.kx[:,None]*f).real
    return np.max(np.sqrt(u**2+v**2))

res = []
for d in [0.03, 0.1, 0.3]:
    Re = Rec + d
    a = np.sqrt(d/R2)
    guess = a*phi1 + a**2*psi2
    F = lambda x: (m.A(Re) @ unpack(x).ravel() + m.quad(unpack(x)).ravel()).reshape(m.np_, m.nq)
    def Fr(x):
        r = F(x)
        z = np.concatenate([r[P+p, :] for p in range(1, P+1)] + [r[P, Q+1:]])
        return np.concatenate([z.real, z.imag])
    sol = root(Fr, pack(guess), method='lm', options={'xtol':1e-14,'ftol':1e-14})
    h = unpack(sol.x)
    am = fund_amp(h)
    resid = np.linalg.norm(Fr(sol.x))
    print(f"delta={d:5.2f}  a_pred={a:.5f}  a_meas={am:.5f}  ratio={am/a:.4f}  resid={resid:.1e}")
