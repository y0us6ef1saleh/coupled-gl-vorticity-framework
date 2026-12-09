import numpy as np, sys, pickle, time
from floq3d import *
k = 0.5; P, Q = 6, 32
st = State2D(k, P, Q); m = st.m
sols = pickle.load(open("sols2d_P6Q32.pkl", "rb"))
betas = [float(x) for x in sys.argv[2].split(",")]
t0 = time.time()
for Re in [float(x) for x in sys.argv[1].split(",")]:
    near = min(sols, key=lambda r: abs(r-Re))
    psi, nf, it = st.newton(sols[near].copy(), Re); sols[Re] = psi
    row = []
    for b in betas:
        fl = Floq3D(st, psi, b, 0.0, 0.0)
        w = np.linalg.eigvals(fl.matrix(Re)); l = w[np.argmax(w.real)]
        row.append((l.real, l.imag))
    print(f"Re={Re:5.2f} nres={nf:.0e} " + "  ".join(f"b={b}:{l:+.5f}" for b, (l, _) in zip(betas, row)) + f"  max|Im|={max(abs(i) for _, i in row):.1e}  t={time.time()-t0:.0f}s", flush=True)
