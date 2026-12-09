import numpy as np
from wnl6 import KolmG

class State2D:
    """2D steady Kolmogorov state (perturbation psi' about psi_b=-cos y) at given Re."""
    def __init__(s, k, P=4, Q=24):
        s.m = KolmG(k, [(1, 1.0)], P, Q)
    def F(s, psi, Re):
        m = s.m
        return (m.A(Re) @ psi.ravel() + m.quad(psi).ravel())
    def J(s, psi, Re):
        m = s.m; n = m.np_*m.nq
        Jq = np.zeros((n, n), complex)
        for j in range(n):
            e = np.zeros(n, complex); e[j] = 1; h = e.reshape(m.np_, m.nq)
            Jq[:, j] = ((m.jac(psi, h) + m.jac(h, psi))*m.Kinv).ravel()
        return m.A(Re) + Jq
    def newton(s, psi, Re, tol=1e-12, itmax=30):
        m = s.m
        for it in range(itmax):
            f = s.F(psi, Re)
            nf = np.linalg.norm(f)
            if nf < tol: break
            J = s.J(psi, Re)
            d = np.linalg.lstsq(J, -f, rcond=1e-10)[0]
            psi = (psi.ravel() + d).reshape(m.np_, m.nq)
            # keep real-field symmetry
            from wnl5 import sym
            psi = sym(m, psi)
        return psi, np.linalg.norm(s.F(psi, Re)), it

class Floq3D:
    def __init__(s, st, psi_prime, beta, thx=0.0, thy=0.0):
        m = st.m; s.m = m; s.beta = beta
        s.P, s.Q = m.P, m.Q
        s.p = m.p; s.q = m.q
        s.kx = (s.p[:, None] + thx)*m.k*np.ones((1, m.nq))
        s.ky = (s.q[None, :] + thy)*np.ones((m.np_, 1))
        s.kz = beta*np.ones((m.np_, m.nq))
        s.K2 = s.kx**2 + s.ky**2 + s.kz**2
        pt = psi_prime + m.pb
        # base velocities and gradients on the physical grid (periodic part, no Bloch for base)
        q_ = m.q[None, :]; kx0 = m.kx[:, None]
        ph = m.phys
        s.U = ph(1j*q_*pt).real; s.V = ph(-1j*kx0*pt).real
        s.Ux = ph(-kx0*q_*pt).real; s.Uy = ph(-q_**2*pt).real
        s.Vx = ph(kx0**2*pt).real;  s.Vy = ph(kx0*q_*pt).real
        # solenoidal basis
        K = np.stack([s.kx, s.ky, s.kz], axis=-1)
        Kn = np.linalg.norm(K, axis=-1)
        Kn_safe = np.where(Kn > 1e-12, Kn, 1.0)
        h = np.stack([s.ky, -s.kx, np.zeros_like(s.kx)], axis=-1)
        hn = np.linalg.norm(h, axis=-1)
        e1 = np.where(hn[..., None] > 1e-12, h/np.where(hn > 1e-12, hn, 1)[..., None], np.array([1.0, 0, 0]))
        e2 = np.cross(K/Kn_safe[..., None], e1)
        n2 = np.linalg.norm(e2, axis=-1)
        e2 = np.where(n2[..., None] > 1e-12, e2/np.where(n2 > 1e-12, n2, 1)[..., None], np.array([0, 1.0, 0]))
        s.e1, s.e2 = e1, e2
        s.zeromode = (Kn < 1e-12)
    def apply(s, c, Re):
        m = s.m
        c = c.reshape(2, m.np_, m.nq)
        uh = c[0][..., None]*s.e1 + c[1][..., None]*s.e2          # (np,nq,3)
        ph = m.phys
        def d(f, comp):  # periodic-part derivatives incl Bloch offsets
            return ph(1j*s.kx*uh[..., comp]), ph(1j*s.ky*uh[..., comp])
        uu = [ph(uh[..., i]) for i in range(3)]
        dx = [ph(1j*s.kx*uh[..., i]) for i in range(3)]
        dy = [ph(1j*s.ky*uh[..., i]) for i in range(3)]
        Nx = -(s.U*dx[0] + s.V*dy[0]) - (uu[0]*s.Ux + uu[1]*s.Uy)
        Ny = -(s.U*dx[1] + s.V*dy[1]) - (uu[0]*s.Vx + uu[1]*s.Vy)
        Nz = -(s.U*dx[2] + s.V*dy[2])
        Nh = np.stack([m.spec(Nx), m.spec(Ny), m.spec(Nz)], axis=-1)
        r1 = np.sum(s.e1*Nh, axis=-1) - s.K2*c[0]/Re
        r2 = np.sum(s.e2*Nh, axis=-1) - s.K2*c[1]/Re
        return np.concatenate([r1.ravel(), r2.ravel()])
    def matrix(s, Re):
        n = 2*s.m.np_*s.m.nq
        M = np.zeros((n, n), complex)
        for j in range(n):
            e = np.zeros(n, complex); e[j] = 1
            M[:, j] = s.apply(e, Re)
        zz = np.where(np.concatenate([s.zeromode.ravel(), s.zeromode.ravel()]))[0]
        M[zz, :] = 0; M[:, zz] = 0
        return M
