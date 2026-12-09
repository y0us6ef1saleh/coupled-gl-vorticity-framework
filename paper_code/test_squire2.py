import numpy as np
from floq3d import *
from wnl6 import KolmG
k = 0.5
st = State2D(k); m = st.m
zero = np.zeros((m.np_, m.nq), complex)
def sector_idx(p0):
    ids = []
    for comp in range(2):
        for iq in range(m.nq):
            ids.append(comp*m.np_*m.nq + (m.P+p0)*m.nq + iq)
    return np.array(ids)
for Re, beta in [(2.6, 0.8), (3.5, 0.5), (3.0, 1.2)]:
    fl = Floq3D(st, zero, beta)
    M = fl.matrix(Re); ids = sector_idx(1)
    w = np.linalg.eigvals(M[np.ix_(ids, ids)]); l3 = w[np.argmax(w.real)]
    at = np.hypot(k, beta); Ret = Re*k/at
    m2 = KolmG(at, [(1,1.0)], 4, 24); idx = m2.sector(1)
    w2 = np.linalg.eigvals(m2.A(Ret)[np.ix_(idx, idx)]); l2 = w2[np.argmax(w2.real)]
    print(f"Re={Re} beta={beta}: 3D p=1 max eig = {l3.real:+.8f}   Squire-mapped 2D = {(l2*k/at).real:+.8f}")
