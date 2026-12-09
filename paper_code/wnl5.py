import numpy as np
from wnl import Kolm, crit

def sym(m, h):
    """enforce real-field symmetry h[-p,-q]=conj(h[p,q])"""
    out = h.copy()
    for pp in range(1, m.P+1):
        out[m.P-pp] = np.conj(h[m.P+pp])[::-1]
    out[m.P, :m.Q] = np.conj(h[m.P, m.Q+1:])[::-1]
    out[m.P, m.Q] = h[m.P, m.Q].real
    return out

def solve(m, A0, rhs):
    return np.linalg.lstsq(A0, rhs.ravel(), rcond=1e-10)[0].reshape(m.np_, m.nq)

def expand(k, P=4, Q=24):
    m = Kolm(k, P, Q)
    Rec = crit(m)
    idx = m.sector(1)
    A0 = m.A(Rec)
    A1 = -m.Avis/Rec**2
    A2 = m.Avis/Rec**3
    A0s = A0[np.ix_(idx, idx)]
    w, V = np.linalg.eig(A0s); v = V[:, np.argmin(abs(w))]
    wl, U = np.linalg.eig(A0s.conj().T); u = U[:, np.argmin(abs(wl))]
    # phi1 normalised: projection amplitude  u^H v = 1 with v scaled s.t. max|u'|=1 (only a scale choice)
    phi1 = np.zeros((m.np_, m.nq), complex)
    phi1[m.P+1] = v
    phi1 = sym(m, phi1)
    ue = m.phys(1j*m.q[None,:]*phi1).real; ve = m.phys(-1j*m.kx[:,None]*phi1).real
    sc = 1/np.max(np.sqrt(ue**2+ve**2))
    phi1 *= sc; v = v*sc
    u = u/np.conj(np.vdot(u, v))      # u^H v = 1
    assert abs(np.vdot(u, v)-1) < 1e-10
    proj = lambda h: np.vdot(u, h[m.P+1])
    secA = lambda h, M: (M @ h.ravel()).reshape(m.np_, m.nq)
    den = proj(secA(phi1, A1))        # = d lambda/dRe (sigma')
    # order 2
    psi2 = sym(m, solve(m, A0, -m.quad(phi1)))
    # order 3: solvability fixes R2
    c3 = m.B(phi1, psi2)
    R2 = (-proj(c3)/den)
    psi3 = sym(m, solve(m, A0, -(R2*secA(phi1, A1) + c3)))
    psi3[m.P+1] -= proj(psi3)*v; psi3 = sym(m, psi3)   # amplitude gauge: no phi1 component
    # order 4
    rhs4 = -(R2*secA(psi2, A1) + m.quad(psi2) + m.B(phi1, psi3))
    psi4 = sym(m, solve(m, A0, rhs4))
    # order 5 solvability fixes R4
    t5 = R2*secA(psi3, A1) + R2**2*secA(phi1, A2) + m.B(phi1, psi4) + m.B(psi2, psi3)
    R4 = -proj(t5)/den
    # vorticity of fundamental (a=1): omega_hat = K2 psi_hat ; spatial mean square
    W2 = np.sum(np.abs(m.K2*phi1)**2)
    return dict(m=m, Rec=Rec, R2=R2.real, R4=R4.real, sigma=den.real, W2=W2.real,
                phi1=phi1, psi2=psi2, u=u, v=v, imag=(abs(R2.imag), abs(R4.imag)),
                psi3=psi3, psi4=psi4)

if __name__ == "__main__":
    for (P, Q) in [(4, 24), (5, 32)]:
        r = expand(0.5, P, Q)
        print(f"k=0.5 P={P} Q={Q}: Rec={r['Rec']:.6f} R2={r['R2']:.6f} R4={r['R4']:.6f} sigma'={r['sigma']:.6f} <W^2>={r['W2']:.5f} imag={r['imag']}")
