"""Linear (v, eta) modal analysis for parallel flows, oblique waves included.

e^{i(kx x + kz z)} e^{lambda t}:
   Lap v_t   = Lap^2 v/Re - i kx U Lap v + i kx U'' v
   eta_t     = Lap eta/Re  - i kx U eta  - i kz U' v          (Lap = D2 - k^2, k^2=kx^2+kz^2)
Boundary conditions v = Dv = eta = 0 at both ends of the grid.
Phase speed c = -Im(lambda)/kx.
Squire: for kz != 0 the least stable v-mode has lambda = cos(theta) * lambda_2D(k, Re cos(theta)).
"""
import numpy as np, scipy.linalg as sl
from scipy.optimize import brentq, minimize_scalar
from .grid import Grid

def operator(grid, prof, Re, kx, kz):
    N = grid.N; nb = N+1; D = grid.D; D2 = grid.D2; I = grid.I
    U, U1, U2 = prof(grid.y)
    k2 = kx*kx+kz*kz; L = D2-k2*I
    A = np.zeros((2*nb, 2*nb), complex); B = np.zeros((2*nb, 2*nb), complex)
    A[:nb, :nb] = (L@L)/Re - 1j*kx*np.diag(U)@L + 1j*kx*np.diag(U2)
    B[:nb, :nb] = L
    A[nb:, nb:] = L/Re - 1j*kx*np.diag(U)
    A[nb:, :nb] = -1j*kz*np.diag(U1)
    B[nb:, nb:] = I
    for r in (0, N):                       # v = 0
        A[r] = 0; B[r] = 0; A[r, r] = 1
    A[1] = 0; B[1] = 0; A[1, :nb] = D[0]   # Dv = 0 at y0
    A[N-1] = 0; B[N-1] = 0; A[N-1, :nb] = D[N]
    for r in (nb, nb+N):                   # eta = 0
        A[r] = 0; B[r] = 0; A[r, r] = 1
    return A, B

def modes(grid, prof, Re, kx, kz, vectors=False):
    A, B = operator(grid, prof, Re, kx, kz)
    if vectors:
        w, vr = sl.eig(A, B)
    else:
        w = sl.eig(A, B, right=False); vr = None
    ok = np.isfinite(w) & (np.abs(w) < 50)
    return (w[ok], None if vr is None else vr[:, ok])

def most_unstable(grid, prof, Re, kx, kz=0.0, crange=(0.05, 1.5), vectors=False):
    """Least stable mode with phase speed in crange (excludes the spurious / continuous branch near c>1.0 by default
    only if crange says so).  Returns lambda (and vector)."""
    w, vr = modes(grid, prof, Re, kx, kz, vectors)
    c = -w.imag/kx if kx != 0 else np.zeros_like(w.real)
    sel = (c > crange[0]) & (c < crange[1])
    if not sel.any(): sel = np.ones_like(sel)
    idx = np.where(sel)[0]; i = idx[np.argmax(w[idx].real)]
    return (w[i], None if vr is None else vr[:, i])

def growth_2d(grid, prof, Re, alpha, crange=(0.05, 0.98)):
    """2D temporal growth rate lambda_r = alpha*c_i of the least stable mode with c in crange."""
    lam, _ = most_unstable(grid, prof, Re, alpha, 0.0, crange)
    return lam.real, -lam.imag/alpha

def max_growth(grid, prof, Re, alo=0.05, ahi=0.6, n0=12, crange=(0.05, 0.98)):
    als = np.linspace(alo, ahi, n0); g = np.array([growth_2d(grid, prof, Re, a, crange)[0] for a in als])
    i = int(np.argmax(g)); lo = als[max(i-1, 0)]; hi = als[min(i+1, n0-1)]
    r = minimize_scalar(lambda a: -growth_2d(grid, prof, Re, a, crange)[0], bounds=(lo, hi), method='bounded', options={'xatol': 1e-5})
    return r.x, -r.fun

def critical_reynolds(grid, prof, Rlo, Rhi, **kw):
    """Smallest Re at which max_alpha growth_2d crosses zero (bisection on the bracket [Rlo,Rhi])."""
    f = lambda R: max_growth(grid, prof, R, **kw)[1]
    if f(Rlo)*f(Rhi) > 0: raise ValueError("bracket does not contain the neutral Re")
    R = brentq(f, Rlo, Rhi, xtol=0.05)
    a, g = max_growth(grid, prof, R, **kw)
    return R, a

def eigenvector_v_eta(grid, prof, Re, kx, kz, target_c=None, crange=(0.05, 0.98)):
    """(lambda, v, eta) of the least stable mode (or the one closest to target_c)."""
    w, vr = modes(grid, prof, Re, kx, kz, True)
    c = -w.imag/kx
    if target_c is None:
        sel = np.where((c > crange[0]) & (c < crange[1]))[0]
        i = sel[np.argmax(w[sel].real)]
    else:
        i = np.argmin(abs(c-target_c)+10*(abs(w.real) > 0.2))
    nb = grid.nb
    return w[i], vr[:nb, i], vr[nb:, i]

def neutral_curve(grid, prof, Res, alo=0.02, ahi=1.2, na=40, crange=(0.05, 0.98)):
    """For each Re return (alpha_lower, alpha_upper): the first upward and the last downward zero crossing of the
    2D temporal growth rate on an alpha scan (nan where there is none, e.g. a stable Re or a branch outside [alo, ahi])."""
    out = []; als = np.linspace(alo, ahi, na)
    for R in Res:
        f = lambda a: growth_2d(grid, prof, R, a, crange)[0]
        g = np.array([f(a) for a in als]); lo = hi = np.nan
        up = [i for i in range(na-1) if g[i] < 0 <= g[i+1]]; dn = [i for i in range(na-1) if g[i] >= 0 > g[i+1]]
        if up: lo = brentq(f, als[up[0]], als[up[0]+1])
        if dn: hi = brentq(f, als[dn[-1]], als[dn[-1]+1])
        out.append((lo, hi))
    return np.array(out)
