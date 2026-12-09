import numpy as np
from scipy.optimize import root

class Kolm:
    def __init__(s, k, P=4, Q=24):
        s.k, s.P, s.Q = k, P, Q
        s.p = np.arange(-P, P+1); s.q = np.arange(-Q, Q+1)
        s.np_, s.nq = len(s.p), len(s.q)
        s.kx = s.p*k
        s.K2 = s.kx[:, None]**2 + s.q[None, :]**2
        s.NX, s.NY = 4*(P+1), 4*(Q+1)   # dealiased padding
        s.zero = (s.p[:, None] == 0) & (s.q[None, :] == 0)
        s.Kinv = np.where(s.zero, 0.0, 1.0/np.where(s.zero, 1.0, s.K2))
        s.build()
    def phys(s, h):
        F = np.zeros((s.NX, s.NY), complex)
        for i, pp in enumerate(s.p):
            F[pp % s.NX, s.q % s.NY] = h[i]
        return np.fft.ifft2(F)*s.NX*s.NY
    def spec(s, f):
        F = np.fft.fft2(f)/(s.NX*s.NY)
        h = np.zeros((s.np_, s.nq), complex)
        for i, pp in enumerate(s.p):
            h[i] = F[pp % s.NX, s.q % s.NY]
        return h
    def jac(s, a, b):
        # J(psi=a, zeta=lap b) = a_y z_x - a_x z_y  (z = lap b)
        z = -s.K2*b
        ax = 1j*s.kx[:, None]*a; ay = 1j*s.q[None, :]*a
        zx = 1j*s.kx[:, None]*z; zy = 1j*s.q[None, :]*z
        P_ = s.phys
        return s.spec(P_(ay)*P_(zx) - P_(ax)*P_(zy))
    def quad(s, psi):      # psi_t from -J(psi',zeta')
        return s.jac(psi, psi)*s.Kinv
    def B(s, a, b):
        return s.quad(a+b) - s.quad(a) - s.quad(b)
    def build(s):
        n = s.np_*s.nq
        Aadv = np.zeros((n, n), complex); Avis = np.zeros((n, n), complex)
        # base: psi_b=-cos y -> hat q=+-1 = -1/2 ; zeta_b = cos y
        pb = np.zeros((s.np_, s.nq), complex)
        i0 = s.P
        pb[i0, s.Q+1] = -0.5; pb[i0, s.Q-1] = -0.5
        for idx in range(n):
            e = np.zeros(n, complex); e[idx] = 1
            h = e.reshape(s.np_, s.nq)
            # zeta_t = -J(psi_b, zeta') - J(psi', zeta_b)
            zt = -s.jac(pb, h) - s.jac(h, pb)
            Aadv[:, idx] = (-zt*s.Kinv).ravel()
            Avis[:, idx] = (-s.K2*h).ravel()   # psi_t = -nu K2 psi
        s.Aadv, s.Avis = Aadv, Avis
        # zero-mode rows/cols removed
        z = s.zero.ravel()
        s.Aadv[z, :] = 0; s.Aadv[:, z] = 0; s.Avis[z, :] = 0; s.Avis[:, z] = 0
    def A(s, Re): return s.Aadv + s.Avis/Re
    def sector(s, pval):
        idx = np.where(np.repeat(s.p, s.nq) == pval)[0]
        return idx

def lam_max(m, Re):
    idx = m.sector(1)
    A = m.A(Re)[np.ix_(idx, idx)]
    w = np.linalg.eigvals(A)
    return w[np.argmax(w.real)]

def crit(m):
    lo, hi = 1.0, 30.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if lam_max(m, mid).real > 0: hi = mid
        else: lo = mid
    return 0.5*(lo+hi)

def wnl(k, P=4, Q=24):
    m = Kolm(k, P, Q)
    Rec = crit(m)
    idx = m.sector(1)
    A0 = m.A(Rec)
    A1 = A0[np.ix_(idx, idx)]
    w, V = np.linalg.eig(A1); j = np.argmin(abs(w)); v = V[:, j]
    wl, U = np.linalg.eig(A1.conj().T); jl = np.argmin(abs(wl)); u = U[:, jl]
    u = u/np.vdot(u, v).conj() if False else u/ np.conj(np.vdot(u, v))   # u^H v = 1
    # normalise v: max physical v' amplitude = 1 at fundamental
    vv = np.zeros((m.np_, m.nq), complex)
    vv[m.P+1] = v.reshape(m.nq)
    vv[m.P-1] = np.conj(v.reshape(m.nq))[::-1]
    phi1 = vv
    # normalise so max |v'| of phi1 field = 1
    vel = m.phys(1j*m.q[None,:]*phi1).real  # u' = psi_y
    velv = m.phys(-1j*m.kx[:,None]*phi1).real
    amp = np.max(np.sqrt(vel**2+velv**2))
    s_ = 1/amp; phi1 = phi1*s_; v = v*s_
    u = u/ np.vdot(u, v)  # ensure u^H v = 1
    n = m.np_*m.nq
    # O(eps^2)
    rhs = -m.quad(phi1).ravel()
    psi2 = np.linalg.lstsq(A0, rhs, rcond=1e-10)[0].reshape(m.np_, m.nq)
    # split by sector
    mean = np.zeros_like(psi2); harm = np.zeros_like(psi2)
    mean[m.P] = psi2[m.P]
    for pp in (-2, 2): harm[m.P+pp] = psi2[m.P+pp]
    AR = -m.Avis/Rec**2
    den = np.vdot(u, (AR @ phi1.ravel())[m.sector(1)])
    out = {}
    for name, ps in (('mean', mean), ('harm2', harm), ('total', psi2)):
        c = m.B(phi1, ps).ravel()[m.sector(1)]
        out[name] = -np.vdot(u, c)/den
    return m, Rec, phi1, psi2, out, amp

if __name__ == "__main__":
    for k in [0.3, 0.5, 0.7, 0.9]:
        m, Rec, phi1, psi2, out, amp = wnl(k)
        print(f"k={k}  Re_c={Rec:.6f}  R2 total={out['total']:.5f}  mean={out['mean']:.5f}  harm2={out['harm2']:.5f}")
