import numpy as np, pickle, time
from floq3d import State2D
from wnl5 import expand
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:4.0f}s]", *a, flush=True)
k = 0.5
log("== coefficients by x-truncation (P=1: mean flow + fundamental only; P=2 adds 2k harmonic ...)")
for P, Q in [(1, 24), (2, 24), (3, 32), (6, 32)]:
    r = expand(k, P, Q)
    log(f"P={P}: Rec={r['Rec']:.5f} R2={r['R2']:.5f} R4={r['R4']:.5f} R4/R2={r['R4']/r['R2']:.4f}")
log("== steady amplitude a(Re): full (P=6) vs mean-flow-only closure (P=1)")
def fund_amp(m, h):
    f = np.zeros_like(h); f[m.P+1] = h[m.P+1]; f[m.P-1] = h[m.P-1]
    u = m.phys(1j*m.q[None, :]*f).real; v = m.phys(-1j*m.kx[:, None]*f).real
    return np.max(np.sqrt(u**2+v**2))
Res = [2.15, 2.3, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 25.0]
out = {}
for P, Q in [(6, 32), (1, 24)]:
    r = expand(k, P, Q); st = State2D(k, P, Q); m = st.m
    a = np.sqrt(0.05/r['R2']); psi = a*r['phi1'] + a**2*r['psi2'] + a**3*r['psi3']
    out[P] = {}
    for Re in Res:
        psi, nf, it = st.newton(psi, Re)
        out[P][Re] = (fund_amp(m, psi), nf)
    log(f"P={P} continuation done")
r6 = expand(k, 6, 32); r1 = expand(k, 1, 24)
from scipy.optimize import brentq
print("Re      a_full   a_meanflow  ratio   |  a(eps^5, full coeffs)  a(eps^5, P=1 coeffs)")
for Re in Res:
    d = Re - r6['Rec']
    a5 = lambda r: np.sqrt(brentq(lambda s: r['R2']*s + r['R4']*s*s - d, 1e-12, 50))
    af, a1 = out[6][Re][0], out[1][Re][0]
    print(f"{Re:5.2f}  {af:.5f}  {a1:.5f}   {a1/af:.4f}   |  {a5(r6):.5f}   {a5(r1):.5f}", flush=True)
