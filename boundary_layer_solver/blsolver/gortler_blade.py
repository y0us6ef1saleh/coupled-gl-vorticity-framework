"""Non-similar (actual boundary-layer) linear Goertler marching on a concave wall with varying curvature and edge velocity.
Units: L = c/sqrt(Re_c), U_ref; Re_L = sqrt(Re_c); xi = s/c; x_L = Re_L*xi; wave exp(i lam z), lam in 1/L; kap(xi) = -L/R(s).
Base flow (U,V,U_x,V_x) from the numerical BL solution (blsolver.bl.BL) interpolated to the marching grid; same operators as gortler_march.March."""
import numpy as np
from scipy.interpolate import CubicSpline
from .gortler_march import March

class MarchBL(March):
    def __init__(s, bl, N=70, ymax=40.0, a=4.0):
        super().__init__(N=N, ymax=ymax, a=a); s.bl = bl; s.yb = np.asarray(bl.grid.y); s.frozen = False; s.fsm = None
    def base(s, xi, Re0):
        d = s.bl.at(xi*Re0); y = s.y
        f = lambda A: CubicSpline(s.yb, A)(np.minimum(y, s.yb[-1]))
        U = f(d['U']); V = f(d['V']); Ux = f(d['Ux']); Vx = f(d['Vx']); Uy = s.D@U; Vy = s.D@V
        return U, Uy, V, Vy, Ux, Vx

def march_blade(m, Re0, lam, kapf, xi0, xi1, dxi, q0, every=10):
    """linear march with kap(xi) callable. returns xis, E(xi)=int(|u|^2+|v|^2+|w|^2)dy, umax(xi), q_final"""
    n = m.nb; N = m.N; y = m.y; q = q0.copy(); xi = xi0; xs = [xi]; E = []; um = []
    def meas(q): u, v, w = q[:n], q[n:2*n], q[2*n:3*n]; return np.trapezoid((abs(u)**2+abs(v)**2+abs(w)**2)[::-1], y[::-1]), abs(u).max()
    e, u_ = meas(q); E.append(e); um.append(u_); k = 0
    while xi < xi1-1e-12:
        xin = min(xi+dxi, xi1); dx = Re0*(xin-xi)
        A0, K, Bx = m.ops(xin, Re0, lam); M = Bx/dx+A0+kapf(xin)*K; rhs = (Bx/dx)@q
        for kk in range(3):
            for r in (kk*n, kk*n+N): M[r] = 0; M[r, r] = 1; rhs[r] = 0
        q = np.linalg.solve(M, rhs); xi = xin; k += 1
        if k % every == 0 or xi >= xi1-1e-12:
            e, u_ = meas(q); xs.append(xi); E.append(e); um.append(u_)
    return np.array(xs), np.array(E), np.array(um), q

def initial_vortex(m, lam, y0=2.5, p=2):
    """streamwise-vortex-like initial state: v ~ y^p exp(-(y/y0)^2), w from continuity, u=0 (no streaks), pressure 0"""
    n = m.nb; y = m.y; v = y**p*np.exp(-(y/y0)**2); q = np.zeros(4*n, complex); q[n:2*n] = v; q[2*n:3*n] = -(m.D@v)/(1j*lam)
    for k in range(3):
        for r in (k*n, k*n+m.N): q[r] = 0
    return q
