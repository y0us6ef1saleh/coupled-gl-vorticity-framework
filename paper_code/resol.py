import numpy as np, sys, time, pickle
from floq3d import *
from wnl5 import sym
k = 0.5; P, Q = int(sys.argv[1]), int(sys.argv[2])
st = State2D(k, P, Q); m = st.m
# start from the low-res solution at Re=10 embedded into the larger spectral box
sols = pickle.load(open("sols2d.pkl", "rb"))
lo = sols[10.0]; psi = np.zeros((m.np_, m.nq), complex)
P0, Q0 = 4, 24
psi[P-P0:P+P0+1, Q-Q0:Q+Q0+1] = lo
t0 = time.time(); out = {}
for Re in [10.0, 15.0, 20.0, 25.0]:
    psi, nf, it = st.newton(psi, Re)
    out[Re] = psi.copy()
    tail = max(abs(psi[:, :3]).max(), abs(psi[:, -3:]).max(), abs(psi[0]).max(), abs(psi[-1]).max())
    print(f"[P{P}Q{Q}] Re={Re} resid={nf:.1e} its={it} tail={tail:.1e} t={time.time()-t0:.0f}s", flush=True)
pickle.dump(out, open(f"sols2d_P{P}Q{Q}.pkl", "wb"))
for thx, betas in [(0.0, [0.5, 0.75, 1.0]), (0.5, [0.25, 0.5, 0.75])]:
    for Re in [25.0]:
        for b in betas:
            fl = Floq3D(st, out[Re], b, thx, 0.0)
            w = np.linalg.eigvals(fl.matrix(Re)); l = w[np.argmax(w.real)]
            print(f"[P{P}Q{Q}] Re={Re} theta_x={thx} beta={b}: lam={l.real:+.5f} {l.imag:+.3f}i   t={time.time()-t0:.0f}s", flush=True)
