import numpy as np
from floq3d import *
from wnl6 import KolmG
k, Re, beta = 0.5, 2.6, 0.8
st = State2D(k)
zero = np.zeros((st.m.np_, st.m.nq), complex)
fl = Floq3D(st, zero, beta)
w = np.linalg.eigvals(fl.matrix(Re)); l3 = w[np.argmax(w.real)]
at = np.hypot(k, beta); Ret = Re*k/at
m2 = KolmG(at, [(1,1.0)], 4, 24)
idx = m2.sector(1)
w2 = np.linalg.eigvals(m2.A(Ret)[np.ix_(idx, idx)]); l2 = w2[np.argmax(w2.real)]
print("3D max eig:", l3)
print("Squire-mapped 2D:", l2*k/at, " (2D at alpha~=%.4f, Re~=%.4f)" % (at, Ret))
