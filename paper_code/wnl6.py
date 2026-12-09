import numpy as np
from wnl import Kolm
from wnl5 import sym, solve

class KolmG(Kolm):
    """Kolmogorov-type base flow U(y)=sum a_j sin(j y); box 2pi x (2pi/k)."""
    def __init__(s, k, base, P=4, Q=24):
        s.base = base
        super().__init__(k, P, Q)
    def build(s):
        n = s.np_*s.nq
        Aadv = np.zeros((n, n), complex); Avis = np.zeros((n, n), complex)
        pb = np.zeros((s.np_, s.nq), complex)
        for j, a in s.base:
            pb[s.P, s.Q+j] += -a/(2*j); pb[s.P, s.Q-j] += -a/(2*j)
        s.pb = pb
        for idx in range(n):
            e = np.zeros(n, complex); e[idx] = 1
            h = e.reshape(s.np_, s.nq)
            zt = -s.jac(pb, h) - s.jac(h, pb)
            Aadv[:, idx] = (-zt*s.Kinv).ravel()
            Avis[:, idx] = (-s.K2*h).ravel()
        z = s.zero.ravel()
        Aadv[z, :] = 0; Aadv[:, z] = 0; Avis[z, :] = 0; Avis[:, z] = 0
        s.Aadv, s.Avis = Aadv, Avis

def expand_g(k, base, P=4, Q=24, parity=None, lo=0.5, hi=200.0):
    m = KolmG(k, base, P, Q)
    qmask = np.ones(m.nq, bool) if parity is None else (m.q % 2 == parity)
    idx = m.sector(1)[qmask]
    def lead(Re):
        w = np.linalg.eigvals(m.A(Re)[np.ix_(idx, idx)])
        return w[np.argmax(w.real)]
    if not (lead(lo).real < 0 < lead(hi).real):
        return None
    a, b = lo, hi
    for _ in range(70):
        c = 0.5*(a+b)
        if lead(c).real > 0: b = c
        else: a = c
    Rec = 0.5*(a+b)
    A0 = m.A(Rec); A1 = -m.Avis/Rec**2; A2 = m.Avis/Rec**3
    A0s = A0[np.ix_(idx, idx)]
    w, V = np.linalg.eig(A0s); order = np.argsort(abs(w))
    j = order[0]; v = V[:, j]
    gap = abs(w[order[1]])/max(abs(w[j]), 1e-300)
    wl, U = np.linalg.eig(A0s.conj().T); u = U[:, np.argmin(abs(wl))]
    phi1 = np.zeros((m.np_, m.nq), complex); phi1[m.P+1][qmask] = v
    phi1 = sym(m, phi1)
    ue = m.phys(1j*m.q[None, :]*phi1).real; ve = m.phys(-1j*m.kx[:, None]*phi1).real
    sc = 1/np.max(np.sqrt(ue**2+ve**2)); phi1 *= sc; v = v*sc
    u = u/np.conj(np.vdot(u, v))
    uf = np.zeros(m.nq, complex); uf[qmask] = u
    vf = np.zeros(m.nq, complex); vf[qmask] = v
    proj = lambda h: np.vdot(uf, h[m.P+1])
    mul = lambda h, M: (M @ h.ravel()).reshape(m.np_, m.nq)
    den = proj(mul(phi1, A1))
    psi2 = sym(m, solve(m, A0, -m.quad(phi1)))
    c3 = m.B(phi1, psi2)
    R2 = -proj(c3)/den
    psi3 = sym(m, solve(m, A0, -(R2*mul(phi1, A1) + c3)))
    psi3[m.P+1] -= proj(psi3)*vf; psi3 = sym(m, psi3)
    psi4 = sym(m, solve(m, A0, -(R2*mul(psi2, A1) + m.quad(psi2) + m.B(phi1, psi3))))
    t5 = R2*mul(psi3, A1) + R2**2*mul(phi1, A2) + m.B(phi1, psi4) + m.B(psi2, psi3)
    R4 = -proj(t5)/den
    # vorticity measures (a=1)
    om1 = m.K2*phi1
    W2a = np.sum(abs(om1)**2).real                         # <omega1^2>
    W2b = np.max(m.phys(om1).real**2)                      # peak omega1^2
    omb = m.K2*m.pb                                        # base vorticity hat
    ob2 = np.sum(abs(omb)**2).real                         # <omega_b^2>
    om2mean = m.K2[m.P]*psi2[m.P]
    cross = np.sum(omb[m.P]*np.conj(om2mean)).real
    W2c = W2a + 2*cross                                    # amplitude-dependent part of <omega_tot^2>
    return dict(m=m, Rec=Rec, lam_im=lead(Rec).imag, gap=gap, R2=R2.real, R4=R4.real,
                sigma=den.real, W2a=W2a, W2b=W2b, W2c=W2c, ob2=ob2,
                phi1=phi1, psi2=psi2, psi3=psi3, uf=uf, imag=max(abs(R2.imag), abs(R4.imag)))

def line(tag, r):
    if r is None: return f"{tag}: no stationary threshold found"
    ra = r['R4']/(r['R2']*r['W2a']/r['ob2']); rb = r['R4']/(r['R2']*r['W2b']/r['ob2'])
    rc = r['R4']/(r['R2']*r['W2c']/r['ob2'])
    return (f"{tag}  Rec={r['Rec']:.4f} Im(lam)={r['lam_im']:.1e} gap={r['gap']:.1e} R2={r['R2']:.4f} R4={r['R4']:.4f} "
            f"| W2a/wb2={r['W2a']/r['ob2']:.3f} W2b/wb2={r['W2b']/r['ob2']:.3f} W2c/wb2={r['W2c']/r['ob2']:.3f} "
            f"| r_a={ra:.3f} r_b={rb:.3f} r_c={rc:.3f}")
