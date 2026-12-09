"""Truncated velocity-vorticity (v, eta) Galerkin model of oblique-wave transition, general parallel base flow.

Fourier modes (n, m): exp(i n alpha x + i m beta z), n >= 0, m >= 0 with the reflection symmetry z -> -z
(oblique pair: mode (n,-m) has the same v and opposite eta).  The mean-flow distortion dU(y,t) is evolved with
   dU_t = dU''/Re + <u'v' forcing>      (open flows: dU = 0 at both ends; channels: fixed volume flux)
and the base flow U_b(y) (profile) is held frozen: this is a *parallel-flow, temporal* model.  The viscous
spreading of U_b is neglected (it is assumed balanced by the slow streamwise development).

Time stepping: Crank-Nicolson for viscous terms, Adams-Bashforth 2 for everything else (the same scheme
as the channel code that the paper's results were obtained with).
"""
import numpy as np, time
from .grid import Grid
from . import linear as Lin

def default_modes(nmax, mmax, parity=True):
    return [(n, m) for n in range(nmax+1) for m in range(mmax+1)
            if (n, m) != (0, 0) and (not parity or (n+m) % 2 == 0)]

def _even(n): return n if n % 2 == 0 else n+1

class Solver:
    def __init__(self, prof, Re, alpha, beta, modes, N=120, y1=None, dt=0.05, Nx=None, Nz=None, stretch=None):
        self.prof = prof; self.Re = float(Re); self.alpha = alpha; self.beta = beta; self.dt = dt
        y1 = prof.y1 if y1 is None else y1
        self.grid = g = Grid(N, prof.y0, y1, stretch); self.N = N; self.nb = N+1
        self.modes = sorted(set(m for m in modes if m != (0, 0)))
        self.nmax = max(m[0] for m in self.modes); self.mmax = max(m[1] for m in self.modes)
        self.Nx = Nx or _even(3*self.nmax+1); self.Nz = Nz or _even(3*self.mmax+1)
        dyy = np.diff(g.y); far = dyy[g.y[1:] < min(20.0, y1)]
        if far.max() > 0.9:
            import warnings
            warnings.warn("largest grid spacing below y=20 is %.2f (> 0.9): in tests, runs with spacing >= 1.07 blew up "
                          "and spacing <= 0.87 were stable; increase N, reduce y1, or use a larger/no stretch" % far.max())
        self.y = g.y; self.D = g.D; self.D2 = g.D2; self.w = g.w; self.I = g.I
        self.Ub, self.U1b, self.U2b = prof(g.y)
        self.flux = prof.flux
        D2, I = g.D2, g.I
        self.M = {}
        for (n, m) in self.modes:
            k2 = (n*alpha)**2+(m*beta)**2; L = D2-k2*I; L2 = L@L
            A = (L - dt/2*L2/self.Re).astype(complex); B = L + dt/2*L2/self.Re
            A[0] = 0; A[0, 0] = 1; A[N] = 0; A[N, N] = 1; A[1] = self.D[0]; A[N-1] = self.D[N]
            Ae = (I - dt/2*L/self.Re).astype(complex); Be = I + dt/2*L/self.Re
            Ae[0] = 0; Ae[0, 0] = 1; Ae[N] = 0; Ae[N, N] = 1
            Lb = L.astype(complex).copy()
            Lb[0] = 0; Lb[0, 0] = 1; Lb[N] = 0; Lb[N, N] = 1; Lb[1] = self.D[0]; Lb[N-1] = self.D[N]
            self.M[(n, m)] = (np.linalg.inv(A), B, np.linalg.inv(Ae), Be, k2, L, np.linalg.inv(Lb))
        Mu = I - dt/2*D2/self.Re; Mu = Mu.copy(); Mu[0] = 0; Mu[0, 0] = 1; Mu[N] = 0; Mu[N, N] = 1
        self.Mui = np.linalg.inv(Mu); self.Bu = I + dt/2*D2/self.Re
        one = np.ones(N+1); one[0] = 0; one[N] = 0; self.Ubv = self.Mui@one

    # ------------------------------------------------------------ spectral <-> physical
    def modeset(self, V, E):
        al, be = self.alpha, self.beta; out = {}
        for (n, m), v in V.items():
            e = E.get((n, m), np.zeros_like(v))
            out[(n, m)] = (n*al, m*be, v, e)
            if m != 0: out[(n, -m)] = (n*al, -m*be, v, -e)
        return out

    def fields(self, Utot, ms, Nx=None, Nz=None):
        Nx = Nx or self.Nx; Nz = Nz or self.Nz; nb = self.nb; D = self.D
        keys = ['u', 'v', 'w', 'ox', 'oy', 'oz']
        G = {k: np.zeros((Nx, Nz, nb), complex) for k in keys}
        def put(k, n, m, val):
            G[k][n % Nx, m % Nz] += val
            if not (n == 0 and m == 0): G[k][(-n) % Nx, (-m) % Nz] += np.conj(val)
        for (n, m), (kx, kz, v, e) in ms.items():
            k2 = kx*kx+kz*kz; Dv = D@v
            u = 1j/k2*(kx*Dv-kz*e); w = 1j/k2*(kz*Dv+kx*e)
            ox = D@w-1j*kz*v; oz = 1j*kx*v-D@u; oy = e
            if n == 0 and m < 0: continue
            for k, val in zip(keys, (u, v, w, ox, oy, oz)): put(k, n, m, val)
        G['u'][0, 0] += Utot; G['oz'][0, 0] += -(D@Utot)
        return {k: np.fft.ifft2(G[k], axes=(0, 1)).real*Nx*Nz for k in keys}

    def nl(self, dU, V, E, out_modes=None):
        """Everything except the viscous term: rotational form u x omega with the total mean flow Ub+dU.
        Returns {(n,m): (RHS of Lap v_t, RHS of eta_t)}, and the mean-flow forcing."""
        Utot = self.Ub+dU
        ms = self.modeset(V, E); F = self.fields(Utot, ms); Nx, Nz = self.Nx, self.Nz
        hx = F['v']*F['oz']-F['w']*F['oy']; hy = F['w']*F['ox']-F['u']*F['oz']; hz = F['u']*F['oy']-F['v']*F['ox']
        H = [np.fft.fft2(h, axes=(0, 1))/(Nx*Nz) for h in (hx, hy, hz)]
        out = {}
        for (n, m) in (out_modes or self.modes):
            hxx, hyy, hzz = [Hh[n % Nx, m % Nz] for Hh in H]
            kx = n*self.alpha; kz = m*self.beta; k2 = kx*kx+kz*kz
            out[(n, m)] = (-k2*hyy-self.D@(1j*kx*hxx+1j*kz*hzz), 1j*kz*hxx-1j*kx*hzz)
        return out, H[0][0, 0].real

    # ------------------------------------------------------------ time stepping
    def step(self, dU, V, E, prev):
        nlv, h0 = self.nl(dU, V, E); dt = self.dt; N = self.N
        if prev is None: prev = (nlv, h0)
        for (n, m) in self.modes:
            Ai, B, Aei, Be, k2, L, _ = self.M[(n, m)]
            a, b = nlv[(n, m)]; pa, pb = prev[0][(n, m)]
            r = B@V[(n, m)]+dt*(1.5*a-0.5*pa); r[[0, 1, N-1, N]] = 0; V[(n, m)] = Ai@r
            if m > 0:
                r = Be@E[(n, m)]+dt*(1.5*b-0.5*pb); r[[0, N]] = 0; E[(n, m)] = Aei@r
            if n == 0:
                V[(n, m)] = V[(n, m)].real+0j; E[(n, m)] = 1j*E[(n, m)].imag
        r = self.Bu@dU+dt*(1.5*h0-0.5*prev[1]); r[0] = 0; r[N] = 0; dUa = self.Mui@r
        if self.flux:
            dUa = dUa - (self.w@dUa)/(self.w@self.Ubv)*self.Ubv
        return dUa, (nlv, h0)

    # ------------------------------------------------------------ initial condition
    def amp(self, V, m=(1, 1)):
        """v_m at y* (spectral interpolation, independent of the node positions)."""
        return self.grid.interp(V[m], self.ystar)

    def ystar_index(self, ystar):
        return int(np.argmin(abs(self.y-ystar)))

    def init(self, a0, ystar=None, eta_zero=False, target_c=None):
        """(1,1) mode = least stable v-eigenvector of the linear operator (c in (0.05,0.98) unless target_c given),
        scaled so that v11(y*) = a0 (real).  y* default: location of max |v11|."""
        lam, v, e = Lin.eigenvector_v_eta(self.grid, self.prof, self.Re, self.alpha, self.beta, target_c)
        if ystar is None: ystar = float(self.y[int(np.argmax(abs(v)))])
        self.ystar = float(ystar); ys = self.ystar_index(ystar)
        sc = a0/self.grid.interp(v, self.ystar); v = v*sc; e = e*sc
        V = {m: np.zeros(self.nb, complex) for m in self.modes}; E = {m: np.zeros(self.nb, complex) for m in self.modes}
        V[(1, 1)] = v.astype(complex)
        if not eta_zero: E[(1, 1)] = e.astype(complex)
        self.ys = ys; self.lam0 = lam
        return np.zeros(self.nb), V, E

    def run(self, T, a0, ystar=None, record_every=10.0, eta_zero=False, target_c=None, verbose=True, state=None):
        """Integrate to time T.  Returns list of records (t, dU, V, E)."""
        if state is None: dU, V, E = self.init(a0, ystar, eta_zero, target_c)
        else: dU, V, E = state
        prev = None; rec = []; dt = self.dt; every = int(round(record_every/dt)); t0 = time.time()
        for s in range(int(round(T/dt))):
            dU, prev = self.step(dU, V, E, prev)
            if (s+1) % every == 0:
                rec.append(((s+1)*dt, dU.copy(), {k: v.copy() for k, v in V.items()}, {k: v.copy() for k, v in E.items()}))
                if verbose and len(rec) % 10 == 0:
                    print("t=%7.1f |v11(y*)|=%.4e max|dU|=%.3e  [%.0fs]" % ((s+1)*dt, abs(self.amp(V)), abs(dU).max(), time.time()-t0), flush=True)
                if not np.isfinite(dU).all() or abs(dU).max() > 0.6:
                    print("stopping: mean-flow distortion exceeds 0.6 or not finite"); break
        return rec

    @classmethod
    def from_squire(cls, prof, Re2d, k, theta_deg, modes, **kw):
        """Oblique wave pair equivalent (Squire) to a 2D wave of wavenumber k at Reynolds number Re2d.
        Re = Re2d / cos(theta), alpha = k cos(theta), beta = k sin(theta)."""
        th = np.deg2rad(theta_deg)
        return cls(prof, Re2d/np.cos(th), k*np.cos(th), k*np.sin(th), modes, **kw)
