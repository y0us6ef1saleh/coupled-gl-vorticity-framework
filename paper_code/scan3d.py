import numpy as np, pickle, sys, time
from floq3d import *
k = 0.5
st = State2D(k); m = st.m
sols = pickle.load(open("sols2d.pkl", "rb"))
Res = [float(x) for x in sys.argv[1].split(",")]
thx, thy = float(sys.argv[2]), float(sys.argv[3])
betas = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
t0 = time.time()
for Re in Res:
    psi = sols[Re]
    row = []
    for b in betas:
        fl = Floq3D(st, psi, b, thx, thy)
        w = np.linalg.eigvals(fl.matrix(Re)); l = w[np.argmax(w.real)]
        row.append(l)
    s = "  ".join(f"b={b}:{l.real:+.4f}{'' if abs(l.imag)<1e-8 else f'({l.imag:+.2f}i)'}" for b, l in zip(betas, row))
    print(f"Re={Re:5.1f} theta=({thx},{thy}) {s}   t={time.time()-t0:.0f}s", flush=True)
