"""Linear parabolised stability equations (LPSE) for the Blasius boundary layer, primitive variables (u,v,w,p).

Disturbance q(x,y,z,t) = qhat(x,y) exp( i( int alpha dx + beta z - omega t ) ), incompressible Navier-Stokes linearised about the
exact similarity solution (U, V non-parallel).  Lengths are made dimensionless with L0 = delta*(x0), velocities with U_inf,
Re0 = U L0/nu = Re_delta*(x0).  Local Reynolds number Re(x) = Re0 s, s = sqrt(x/x0), x0 = Re0/1.72078^2 (in L0).
Parabolisation: qhat_xx and alpha_x terms are dropped; the pressure term dp/dx is dropped by default (keep_px=True keeps it
and makes the march unstable for small steps - that is check 2 of the pre-NPSE list).
Normalisation: int qhat^H d qhat/dx dy = 0 (velocity components, Clenshaw-Curtis weights), enforced by iterating alpha.
Modes: 'nonparallel' (V, U_x, V_x included, base evolves with x), 'parallel' (base frozen at x0, V=0, no x-derivatives of the base).
"""
import numpy as np, scipy.linalg as sl
from scipy.integrate import solve_ivp
from .grid import Grid

DSTAR = 1.72078
_F2 = 0.332057336215196

def _blasius_dense(emax=40.0):
    sol = solve_ivp(lambda e, y: [y[1], y[2], -0.5*y[0]*y[2]], [0, emax], [0, 0, _F2], rtol=1e-12, atol=1e-13, dense_output=True)
    # rescale: standard f''(0) = 0.33205733 satisfies f' -> 1 for the f''' + f f''/2 = 0 normalisation only if f''(0) is the exact value
    return sol

_BL = None
def blasius_f(eta):
    """f, f', f'' of f''' + f f''/2 = 0 (f(0)=f'(0)=0, f'(inf)=1), vectorised; beyond eta=40 uses the asymptote."""
    global _BL
    if _BL is None: _BL = _blasius_dense()
    eta = np.asarray(eta, float); e = np.minimum(eta, 40.0)
    y = _BL.sol(e) if hasattr(_BL, 'sol') else _BL(e)
    f, f1, f2 = y[0], y[1], y[2]
    far = eta > 40.0
    if far.any():
        f = np.where(far, f[...] + (eta-40.0)*f1, f); f1 = np.where(far, 1.0, f1); f2 = np.where(far, 0.0, f2)
    return f, f1, f2

class LPSE:
    def __init__(self, Re0, F=None, omega=None, beta=0.0, N=80, ymax=40.0, stretch=6.0, mode='nonparallel',
                 keep_px=False, weight='uvw'):
        self.Re0 = Re0; self.beta = beta; self.mode = mode; self.keep_px = keep_px; self.weight = weight
        self.omega = omega if omega is not None else F*Re0           # omega L0 / U = F Re0
        self.grid = Grid(N, 0.0, ymax, stretch); self.N = N; self.nb = N+1
        self.x0 = Re0/DSTAR**2
        self.I = np.eye(self.nb); self.Z = np.zeros((self.nb, self.nb))

    # ---------------------------------------------------------------- base flow at station x (units of L0)
    def base(self, x):
        y = self.grid.y; Re0 = self.Re0
        if self.mode == 'parallel': x = self.x0
        s = np.sqrt(x/self.x0); eta = DSTAR*y/s
        f, f1, f2 = blasius_f(eta)
        U = f1; Uy = f2*DSTAR/s
        if self.mode == 'parallel':
            return dict(U=U, Uy=Uy, Ux=0*U, V=0*U, Vx=0*U, Re=Re0)
        etax = -eta/(2*x); Ux = f2*etax
        c = DSTAR/(2*Re0); g = eta*f1-f
        V = c*g/s; Vx = -c/(2*x*s)*(eta**2*f2+g)
        return dict(U=U, Uy=Uy, Ux=Ux, V=V, Vx=Vx, Re=Re0)

    # ---------------------------------------------------------------- operator pieces: A0 + alpha A1 + alpha^2 A2 (q coefficient), B(alpha) (dq/dx coefficient)
    def pieces(self, x, om=None, beta=None):
        b = self.base(x); n = self.nb; D = self.grid.D; D2 = self.grid.D2; I = self.I; Z = self.Z
        Re = b['Re']; beta = self.beta if beta is None else beta; om = self.omega if om is None else om
        U = np.diag(b['U']); V = np.diag(b['V']); Uy = np.diag(b['Uy']); Ux = np.diag(b['Ux']); Vx = np.diag(b['Vx'])
        visc0 = (-D2+beta**2*I)/Re                       # -(1/Re)(D2 - beta^2)
        A0 = np.zeros((4*n, 4*n), complex); A1 = np.zeros_like(A0); A2 = np.zeros_like(A0)
        def sl_(i, j): return slice(i*n, (i+1)*n), slice(j*n, (j+1)*n)
        # u momentum
        A0[sl_(0, 0)] = -1j*om*I+Ux+V@D+visc0;      A1[sl_(0, 0)] = 1j*U;  A2[sl_(0, 0)] = I/Re
        A0[sl_(0, 1)] = Uy;                          A1[sl_(0, 3)] = 1j*I
        # v momentum
        A0[sl_(1, 0)] = Vx
        A0[sl_(1, 1)] = -1j*om*I-Ux+V@D+visc0;      A1[sl_(1, 1)] = 1j*U;  A2[sl_(1, 1)] = I/Re       # V_y = -U_x
        A0[sl_(1, 3)] = D
        # w momentum
        A0[sl_(2, 2)] = -1j*om*I+V@D+visc0;         A1[sl_(2, 2)] = 1j*U;  A2[sl_(2, 2)] = I/Re
        A0[sl_(2, 3)] = 1j*beta*I
        # continuity
        A1[sl_(3, 0)] = 1j*I;  A0[sl_(3, 1)] = D;  A0[sl_(3, 2)] = 1j*beta*I
        # boundary rows (Dirichlet u,v,w at wall and top)
        for k in range(3):
            for r in (0, self.N):
                row = k*n+r
                for M in (A0, A1, A2): M[row] = 0
                A0[row, row] = 1
        self._b = b
        Bx = np.zeros((4*n, 4*n), complex); Bcoef = np.diag(b['U']).astype(complex); self._U = b['U']; self._Re = Re
        return A0, A1, A2, b

    def Bmat(self, alpha, b):
        n = self.nb; Re = b['Re']; Bx = np.zeros((4*n, 4*n), complex)
        d = np.diag(b['U']-2j*alpha/Re*np.ones(n))
        for k in range(3):
            Bx[k*n:(k+1)*n, k*n:(k+1)*n] = d
            for r in (0, self.N): Bx[k*n+r] = 0
        if self.keep_px: Bx[0:n, 3*n:4*n] = self.I
        Bx[3*n:, 0:n] = self.I
        return Bx

    # ---------------------------------------------------------------- local spatial eigenproblem of the PSE operator (x-derivative dropped)
    def local_modes(self, x):
        A0, A1, A2, b = self.pieces(x); m = A0.shape[0]
        L = np.block([[A0, np.zeros((m, m))], [np.zeros((m, m)), np.eye(m)]])
        M = np.block([[-A1, -A2], [np.eye(m), np.zeros((m, m))]])
        w, v = sl.eig(L, M)
        ok = np.isfinite(w) & (abs(w) < 20)
        return w[ok], v[:m, ok]

    def local_mode(self, x, guess):
        w, v = self.local_modes(x); k = np.argmin(abs(w-guess)); return w[k], v[:, k]

    # ---------------------------------------------------------------- integrals
    def _vel(self, q):
        n = self.nb; return q[:3*n].reshape(3, n)
    def _wts(self):
        return self.grid.w
    def inner(self, qa, qb):
        """int qa^H qb dy over the velocity components"""
        a = self._vel(qa); b = self._vel(qb); w = self._wts()
        if self.weight == 'u': return np.sum(w*np.conj(a[0])*b[0])
        if self.weight == 'energy_v': return np.sum(w*np.conj(a[1])*b[1])
        return np.sum(w*np.sum(np.conj(a)*b, axis=0))

    # ---------------------------------------------------------------- one marching step
    def step(self, q, alpha, x, dx, tol=1e-11, maxit=40, method='secant'):
        """advance qhat from x to x+dx; returns qnew, alpha_new, number of iterations, residual history"""
        A0, A1, A2, b = self.pieces(x+dx); hist = []
        def solve(al):
            B = self.Bmat(al, b); M = A0+al*A1+al**2*A2+B/dx
            qn = np.linalg.solve(M, (B/dx)@q); return qn
        def resid(al):
            qn = solve(al); return -1j*self.inner(qn, (qn-q)/dx)/self.inner(qn, qn), qn   # alpha_new - alpha
        a = alpha; r, qn = resid(a); hist.append(abs(r)); it = 1
        if method == 'fixed':
            while abs(r) > tol and it < maxit:
                a = a+r; r, qn = resid(a); hist.append(abs(r)); it += 1
            return qn, a+r if abs(r) <= tol else a, it, hist
        # secant on g(a) = r(a)
        a0, g0 = a, r; a1 = a+r
        r1, qn = resid(a1); hist.append(abs(r1)); it += 1
        while abs(r1) > tol and it < maxit:
            den = r1-g0
            a2 = a1 - r1*(a1-a0)/den if abs(den) > 0 else a1+r1
            a0, g0, a1 = a1, r1, a2
            r1, qn = resid(a1); hist.append(abs(r1)); it += 1
        return qn, a1, it, hist

    def march(self, x_end, dx, q0, alpha0, tol=1e-11, method='secant', keep=True):
        """march from x0 to x_end with constant dx; returns arrays x, alpha, q (list), iterations"""
        x = self.x0; q = q0.copy(); a = alpha0
        X = [x]; AL = [a]; Q = [q.copy()]; ITS = []
        nsteps = int(round((x_end-self.x0)/dx))
        for i in range(nsteps):
            q, a, it, h = self.step(q, a, x, dx, tol=tol, method=method); x = self.x0+(i+1)*dx
            X.append(x); AL.append(a); ITS.append(it)
            if keep: Q.append(q.copy())
        return np.array(X), np.array(AL), Q, np.array(ITS)

    def init_local(self, guess):
        """initial condition: local eigenfunction of the PSE operator at x0 (unit max |u|) and its alpha"""
        a, q = self.local_mode(self.x0, guess)
        n = self.nb; q = q/np.abs(q[:n]).max()*np.exp(-1j*np.angle(q[np.argmax(abs(q[:n]))]))
        # make normalisation integral small for the first step: fine, step() iterates alpha
        return a, q

    def umax(self, q): return np.abs(q[:self.nb]).max()
