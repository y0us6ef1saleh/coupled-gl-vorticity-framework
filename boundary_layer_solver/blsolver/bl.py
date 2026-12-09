"""Non-similar 2-D laminar boundary-layer solver for an arbitrary edge velocity Ue(x) (incompressible, steady), and the
base flow it provides to LPSE/NPSE.  Same non-dimensionalisation as pse.py: lengths L0, velocities U_ref, viscous coefficient 1/Re0, x from a
virtual origin; the march starts at x0 = Re0/1.72078^2 from the local Falkner-Skan profile with m0 = x0 Ue'(x0)/Ue(x0), Ue(x0) = 1.
   u u_x + v u_y = Ue Ue' + u_yy/Re0,   u_x + v_y = 0,   u(0)=0, u(ymax)=Ue(x), v(0)=0.
Discretisation: Chebyshev collocation in y (Grid), BDF1 first step then BDF2 in x, Picard iteration per step; v from continuity.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from .grid import Grid
from .pse import LPSE, DSTAR

def fs_profile(m, emax=40.0):
    """Falkner-Skan f,f',f'' on a dense output: f''' + f f'' + beta (1-f'^2) = 0, beta = 2m/(m+1), eta = y sqrt((m+1)/2 Ue Re0/x), f(0)=f'(0)=0, f'(inf)=1 (shooting on f''(0))."""
    def shoot(s):
        hi = lambda e, y: y[1]-1.5
        hi.terminal = True
        lo = lambda e, y: y[1]+0.5
        lo.terminal = True
        return solve_ivp(lambda e, y: [y[1], y[2], -y[0]*y[2]-2*m/(m+1)*(1-y[1]**2)], [0, emax], [0, 0, s], rtol=1e-12, atol=1e-13, dense_output=True, events=(hi, lo))
    from scipy.optimize import brentq
    g = lambda s: shoot(s).y[1, -1]-1.0
    s0 = brentq(g, 0.05, 1.5) if m > -0.0904 else None
    return shoot(s0)

class BL:
    def __init__(self, Re0, Ue, dUe=None, xend=None, dx=1.0, N=100, ymax=40.0, stretch=10.0, m0=None, x0=None):
        self.Re0 = Re0; self.x0 = x0 if x0 is not None else Re0/DSTAR**2; self.Ue = Ue; self.dx = dx
        self.grid = Grid(N, 0.0, ymax, stretch); self.nb = N+1; g = self.grid; n = self.nb
        h = 1e-5*self.x0; self.dUe = dUe if dUe is not None else (lambda x: (Ue(x+h)-Ue(x-h))/(2*h))
        if m0 is None: m0 = self.x0*self.dUe(self.x0)/Ue(self.x0)
        self.m0 = m0
        Dm = g.D.copy(); Dm[0] = 0; Dm[0, 0] = 1; self.P = np.linalg.inv(Dm)          # v = P rhs with v(0)=0 : D v = rhs (rows 1..N), row 0: v=0
        self.xs = [self.x0]; self.Us = [self._start()]; self.Vs = [self._vcont(self.Us[0], None, 0)]
        if xend is not None: self.march(xend)

    def _start(self):
        m = self.m0; sol = fs_profile(m); eta = np.sqrt((m+1)/2*self.Re0/self.x0)*self.grid.y
        return self.Ue(self.x0)*sol.sol(np.minimum(eta, 40.0))[1]

    def _vcont(self, u, ux, kind):
        if ux is None:                                     # start station: v from the similarity solution
            m = self.m0; sol = fs_profile(m); eta = np.sqrt((m+1)/2*self.Re0/self.x0)*self.grid.y
            f, f1, f2 = sol.sol(np.minimum(eta, 40.0))[:3]
            return -np.sqrt(2*self.Ue(self.x0)/((m+1)*self.Re0*self.x0))*((m+1)/2*f+(m-1)/2*eta*f1)
        rhs = -ux.copy(); rhs[0] = 0; return self.P@rhs

    def march(self, xend):
        g = self.grid; n = self.nb; D = g.D; D2 = D@D; Re0 = self.Re0; dx = self.dx; I = np.eye(n)
        nst = int(round((xend-self.xs[-1])/dx))
        for i in range(nst):
            xn = self.xs[-1]+dx; u1 = self.Us[-1]; u2 = self.Us[-2] if len(self.Us) > 1 else None
            if u2 is None: a = 1.0/dx; Rr = u1/dx        # u_x = a u - Rr   (BDF1)
            else: a = 1.5/dx; Rr = (2*u1-0.5*u2)/dx       # BDF2: (3u-4u1+u2)/(2dx)
            Ue = self.Ue(xn); src = Ue*self.dUe(xn); u = u1.copy()
            for it in range(60):
                ux = a*u-Rr; v = self._vcont(u, ux, 1); uy = D@u
                M = np.diag(u*a)+np.diag(v)@D-D2/Re0
                rhs = u*Rr+src                                          # u u_x = u_prev (a u_new - Rr)
                M[0] = 0; M[0, 0] = 1; M[-1] = 0; M[-1, -1] = 1; rhs[0] = 0; rhs[-1] = Ue
                un = np.linalg.solve(M, rhs)
                if abs(un-u).max() < 1e-13: u = un; break
                u = 0.5*un+0.5*u if it > 20 else un
            ux = a*u-Rr; self.xs.append(xn); self.Us.append(u); self.Vs.append(self._vcont(u, ux, 1))
        self._splines()

    def _splines(self):
        X = np.array(self.xs); U = np.array(self.Us); V = np.array(self.Vs)
        Ux = np.gradient(U, X, axis=0, edge_order=2); Vx = np.gradient(V, X, axis=0, edge_order=2)
        Uy = U@self.grid.D.T
        self.X = X; self.spl = {k: CubicSpline(X, A, axis=0) for k, A in (('U', U), ('V', V), ('Ux', Ux), ('Vx', Vx), ('Uy', Uy))}

    def at(self, x):
        return {k: s(x) for k, s in self.spl.items()}

class LPSE_BL(LPSE):
    """LPSE (and NPSE through multiple inheritance) whose base flow is a numerical BL solution."""
    def __init__(self, bl, **kw):
        kw.setdefault('N', bl.nb-1); super().__init__(bl.Re0, **kw); self.bl = bl; self.x0 = bl.x0
        assert abs(self.grid.y-bl.grid.y).max() < 1e-12
    def base(self, x):
        d = self.bl.at(x); d['Re'] = self.Re0; return d
