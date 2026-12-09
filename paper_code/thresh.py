import numpy as np, sys, pickle, time
from floq3d import *
k = 0.5; P, Q = 6, 32
st = State2D(k, P, Q); m = st.m
sols = pickle.load(open("sols2d_P6Q32.pkl", "rb"))
Res = [float(x) for x in sys.argv[1].split(",")]
betas = [0.6, 0.7, 0.75, 0.8, 0.9]
t0 = time.time()
for Re in Res:
    if Re in sols: psi = sols[Re]
    else:
        near = min(sols, key=lambda r: abs(r-Re))
        psi, nf, it = st.newton(sols[near].copy(), Re); sols[Re] = psi
    row = []
    for b in betas:
        fl = Floq3D(st, psi, b, 0.0, 0.0)
        w = np.linalg.eigvals(fl.matrix(Re)); l = w[np.argmax(w.real)]
        row.append(l.real)
    print(f"[P6Q32] Re={Re:5.1f} theta=0: " + "  ".join(f"b={b}:{l:+.5f}" for b, l in zip(betas, row)) + f"   t={time.time()-t0:.0f}s", flush=True)
