import numpy as np, sys, time, pickle
from floq3d import *
from wnl6 import expand_g
k = 0.5
st = State2D(k); m = st.m
r = expand_g(k, [(1,1.0)], 4, 24)
Rec = r['Rec']
d0 = 0.1; a = np.sqrt(d0/r['R2'])
psi = a*r['phi1'] + a**2*r['psi2'] + a**3*r['psi3']
Res = [2.15, 2.3, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0]
sols = {}
t0 = time.time()
for Re in Res:
    psi, nf, it = st.newton(psi, Re)
    tail = max(abs(psi[:, :3]).max(), abs(psi[:, -3:]).max(), abs(psi[0]).max(), abs(psi[-1]).max())
    J = st.J(psi, Re); w = np.linalg.eigvals(J)
    w = w[np.argsort(-w.real)]
    amp = np.abs(psi[m.P+1]).max()
    sols[Re] = psi.copy()
    print(f"Re={Re:5.2f} newton resid={nf:.1e} its={it} |psi_p1|max={amp:.4f} tail={tail:.1e}  2D top eig: {w[0]:.4e} {w[1]:.4e} {w[2]:.4e}   t={time.time()-t0:.0f}s", flush=True)
    pickle.dump(sols, open("sols2d.pkl", "wb"))
