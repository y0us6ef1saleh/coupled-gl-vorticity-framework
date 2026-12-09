import numpy as np, pickle
from floq3d import State2D, Floq3D
from sec3d import Spec3D
k = 0.5; P = 6; Q = 32; beta = 0.7; Re_s = 19.13835632; M_ = 3
st = State2D(k, P, Q); m = st.m
sols = pickle.load(open("sols2d_P6Q32.pkl", "rb"))
psi, nf, it = st.newton(sols[20.0].copy(), Re_s); assert nf < 1e-12
spec = Spec3D(st, beta, M=M_, NZ=16); np_, nq = m.np_, m.nq
fl1 = Floq3D(st, psi, beta); w, V = np.linalg.eig(fl1.matrix(Re_s)); j = np.argmax(w.real); v = V[:, j]
print("lambda =", w[j])
W1 = np.zeros((2*M_+1, np_, nq, 3), complex); W1[M_+1] = spec.from_coef(fl1, v)
for mm in range(1, M_+1): W1[M_-mm] = np.conj(W1[M_+mm][::-1, ::-1, :])
ph = lambda h: spec.phys(h).real
mag = np.sqrt(sum(ph(W1[..., i])**2 for i in range(3))).max(); W1 /= mag
Kk = np.stack([spec.kx, spec.ky, spec.kz], -1)
u = [ph(W1[..., i]) for i in range(3)]
du = [[ph(1j*K*W1[..., i]) for K in (spec.kx, spec.ky, spec.kz)] for i in range(3)]   # du[i][j] = d_j u_i
omh = 1j*np.cross(Kk, W1); om = [ph(omh[..., i]) for i in range(3)]
zm = lambda f: f.mean(axis=2)
NX, NY = u[0].shape[0], u[0].shape[1]
kxg = k*np.fft.fftfreq(NX, 1/NX); kyg = np.fft.fftfreq(NY, 1/NY)
dx = lambda f: np.fft.ifft2(1j*kxg[:, None]*np.fft.fft2(f)).real
dy = lambda f: np.fft.ifft2(1j*kyg[None, :]*np.fft.fft2(f)).real
S = [zm(sum(om[jj]*du[i][jj] for jj in range(3))) for i in range(3)]               # <omega_j d_j u_i>   (stretching/tilting by the wave itself)
F = [dx(zm(u[0]*om[i])) + dy(zm(u[1]*om[i])) for i in range(3)]                     # d_j <u_j omega_i>   (vorticity-flux divergence)
C = [zm(u[1]*om[2]-u[2]*om[1]), zm(u[2]*om[0]-u[0]*om[2]), zm(u[0]*om[1]-u[1]*om[0])]  # <u' x omega'>
Sig = [dy(C[2]), -dx(C[2]), dx(C[1]) - dy(C[0])]                                       # curl <u' x omega'>
rms = lambda f: np.sqrt(np.mean(f**2))
print("\ncomponent   rms(stretching S)   rms(flux div F)   rms(S-F)   rms(curl<u x w>)   |S-F-curl|")
for i, nm in enumerate("xyz"):
    print(f"   {nm}        {rms(S[i]):.5f}          {rms(F[i]):.5f}        {rms(S[i]-F[i]):.5f}       {rms(Sig[i]):.5f}        {rms(S[i]-F[i]-Sig[i]):.1e}")
tot = lambda L: np.sqrt(sum(np.mean(f**2) for f in L))
print(f"\ntotal rms: stretching={tot(S):.5f}  flux-div={tot(F):.5f}  source={tot(Sig):.5f}")
print("max |mean spanwise (z) velocity source| components x,y (should vanish by z-reflection):", rms(Sig[0]), rms(Sig[1]))
