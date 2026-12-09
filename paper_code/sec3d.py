import numpy as np
from floq3d import State2D, Floq3D

def sym3(u):
    return 0.5*(u + np.conj(u[::-1, ::-1, ::-1, :]))

class Spec3D:
    def __init__(s, st, beta, M=3, NZ=16):
        m = st.m; s.st = st; s.m = m; s.beta = beta; s.M = M
        s.P, s.Q = m.P, m.Q; s.np_, s.nq = m.np_, m.nq
        s.zm = np.arange(-M, M+1); s.nm = 2*M+1
        s.kx = (m.p*m.k)[None, :, None]*np.ones((s.nm, 1, s.nq))
        s.ky = m.q[None, None, :]*np.ones((s.nm, s.np_, 1))
        s.kz = (s.zm*beta)[:, None, None]*np.ones((1, s.np_, s.nq))
        s.K2 = s.kx**2 + s.ky**2 + s.kz**2
        s.zero = (s.K2 < 1e-12)
        s.Kinv2 = np.where(s.zero, 0.0, 1.0/np.where(s.zero, 1.0, s.K2))
        s.NX, s.NY, s.NZ = m.NX, m.NY, NZ
        s.ip = np.ix_(m.p % s.NX, m.q % s.NY, s.zm % NZ)
        s.NN = s.NX*s.NY*s.NZ
    def phys(s, h):
        F = np.zeros((s.NX, s.NY, s.NZ), complex)
        F[s.ip] = np.transpose(h, (1, 2, 0))
        return np.fft.ifftn(F)*s.NN
    def spec(s, f):
        F = np.fft.fftn(f)/s.NN
        return np.transpose(F[s.ip], (2, 0, 1))
    def proj(s, N):   # N (nm,np,nq,3)
        K = np.stack([s.kx, s.ky, s.kz], axis=-1)
        kdn = np.sum(K*N, axis=-1)*s.Kinv2
        return N - K*kdn[..., None]
    def conv(s, a, b):
        ha = [s.phys(a[..., i]) for i in range(3)]
        hb = [s.phys(b[..., i]) for i in range(3)]
        ks = (s.kx, s.ky, s.kz)
        ga = [[s.phys(1j*kk*a[..., i]) for kk in ks] for i in range(3)]
        gb = [[s.phys(1j*kk*b[..., i]) for kk in ks] for i in range(3)]
        out = np.zeros(a.shape, complex)
        for i in range(3):
            f = sum(ha[j]*gb[i][j] for j in range(3)) + sum(hb[j]*ga[i][j] for j in range(3))
            out[..., i] = -s.spec(f)
        return s.proj(out)
    def quad(s, a):
        return 0.5*s.conv(a, a)
    def base_field(s, psi_tot):
        U = np.zeros((s.nm, s.np_, s.nq, 3), complex)
        U[s.M, :, :, 0] = 1j*s.m.q[None, :]*psi_tot
        U[s.M, :, :, 1] = -1j*(s.m.p*s.m.k)[:, None]*psi_tot
        return U
    def Aop(s, Re, Us, u):
        return s.conv(Us, u) - s.K2[..., None]*u/Re
    # ---- sector helpers (coefficient space of Floq3D) ----
    def sector(s, psi_prime, Re, mi):
        fl = Floq3D(s.st, psi_prime, mi*s.beta)
        M = fl.matrix(Re)
        return fl, M
    def to_coef(s, fl, hs):     # hs (np,nq,3)
        c1 = np.sum(fl.e1*hs, axis=-1); c2 = np.sum(fl.e2*hs, axis=-1)
        return np.concatenate([c1.ravel(), c2.ravel()])
    def from_coef(s, fl, c):
        c = c.reshape(2, s.np_, s.nq)
        return c[0][..., None]*fl.e1 + c[1][..., None]*fl.e2
