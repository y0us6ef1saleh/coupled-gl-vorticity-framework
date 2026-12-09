import numpy as np, time
from wnl5 import expand
from floq3d import State2D
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:4.0f}s]", *a, flush=True)
def yfft(f): return np.fft.fft(np.mean(f, axis=0))/f.shape[1]
def kappa_of(r):
    m = r['m']; phi1 = r['phi1']
    vp = m.phys(-1j*m.kx[:, None]*phi1).real; wp = m.phys(m.K2*phi1).real
    Phi = yfft(vp*wp)
    return 2*Phi[1].imag, abs(Phi[1].real), abs(Phi[3])*2, Phi
log("== closed form of the mean-flow closure:  U0 = 1 - kappa*Re*a^2 ,  marginality  Re*U0 = Re_c")
print("k    Rc      kappa   E1=<w'^2>  kappa/E1   |  R2(P=1)  kappa*Rc^2 |  R4(P=1)  2k^2Rc^3 | R2(full) R4(full)  R4/R2(full)  2*kappa*Rc", flush=True)
rows = {}
for k in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    r6 = expand(k, 6, 32); r1 = expand(k, 1, 24)
    kap, re1, q3, Phi = kappa_of(r6); Rc = r6['Rec']
    rows[k] = (Rc, kap)
    print(f"{k:.1f}  {Rc:.4f}  {kap:.5f}  {r6['W2']:.5f}   {kap/r6['W2']:.4f}   |  {r1['R2']:.5f}  {kap*Rc**2:.5f} |  {r1['R4']:.5f}  {2*kap**2*Rc**3:.5f} | {r6['R2']:.5f}  {r6['R4']:.5f}  {r6['R4']/r6['R2']:.4f}  {2*kap*Rc:.4f}   [Re(Phi1)={re1:.1e}, |Phi3|*2={q3:.1e}]", flush=True)
log("== steady states vs closed form (k=0.5): mean-flow amplitude U0 and fundamental a")
k = 0.5; Rc, kap = rows[k]
for P, Q in [(1, 24), (6, 32)]:
    r = expand(k, P, Q); st = State2D(k, P, Q); m = st.m
    a0 = np.sqrt(0.05/r['R2']); psi = a0*r['phi1'] + a0**2*r['psi2'] + a0**3*r['psi3']
    for Re in [2.15, 3.0, 4.0, 5.0, 8.0, 10.0, 15.0, 20.0, 25.0]:
        psi, nf, it = st.newton(psi, Re)
        U0 = 1 - 2*psi[m.P, m.Q+1].real
        f = np.zeros_like(psi); f[m.P+1] = psi[m.P+1]; f[m.P-1] = psi[m.P-1]
        a = np.max(np.sqrt(m.phys(1j*m.q[None, :]*f).real**2 + m.phys(-1j*m.kx[:, None]*f).real**2))
        a_cf = np.sqrt((Re-Rc)/(kap*Re**2))
        print(f"  P={P} Re={Re:5.2f}  U0={U0:.5f}  Rc/Re={Rc/Re:.5f}   a={a:.5f}  closed-form a={a_cf:.5f}  ratio={a/a_cf:.4f}", flush=True)
