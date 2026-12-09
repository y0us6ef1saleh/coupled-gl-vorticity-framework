import numpy as np, time
from wnl5 import expand
from floq3d import State2D
k = 0.5; Rc = 2.048901; kap = 0.24941
Res = [2.15, 2.3, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 25.0]
for P, Q in [(1, 24), (6, 32)]:
    r = expand(k, P, Q); st = State2D(k, P, Q); m = st.m
    a0 = np.sqrt(0.05/r['R2']); psi = a0*r['phi1'] + a0**2*r['psi2'] + a0**3*r['psi3']
    for Re in Res:
        psi, nf, it = st.newton(psi, Re)
        U0 = 1 - 2*psi[m.P, m.Q+1].real
        f = np.zeros_like(psi); f[m.P+1] = psi[m.P+1]; f[m.P-1] = psi[m.P-1]
        a = np.max(np.sqrt(m.phys(1j*m.q[None, :]*f).real**2 + m.phys(-1j*m.kx[:, None]*f).real**2))
        a_cf = np.sqrt((Re-Rc)/(kap*Re**2))
        print(f"P={P} Re={Re:5.2f} resid={nf:.0e} U0={U0:.5f} Rc/Re={Rc/Re:.5f} | a={a:.5f} closed-form={a_cf:.5f} ratio={a/a_cf:.4f}", flush=True)
