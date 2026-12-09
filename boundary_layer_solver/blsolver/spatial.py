"""Spatial linear stability (real omega, beta; complex alpha) of parallel flows, plus Gaster conversion and N-factor.

Convention e^{i(alpha x + beta z - omega t)}, so the temporal eigenvalue is lambda = -i omega.  Spatial amplification
rate is -Im(alpha).  The (v, eta) operator is a quartic polynomial eigenproblem in alpha, solved exactly by companion
linearisation (no Gaster approximation).  The parallel-flow assumption is kept: this is the *local* spatial analysis
used in e^N methods, not a PSE / non-parallel calculation.
"""
import numpy as np, scipy.linalg as sl
from . import linear as Lin

def polynomial_matrices(grid, prof, Re, omega, beta):
    N = grid.N; nb = N+1; D2 = grid.D2; D = grid.D; I = grid.I; Z = np.zeros((nb, nb))
    U, U1, U2 = prof(grid.y); lam = -1j*omega; Db = D2-beta**2*I
    A = [np.zeros((2*nb, 2*nb), complex) for _ in range(5)]
    A[0][:nb, :nb] = lam*Db-(Db@Db)/Re
    A[1][:nb, :nb] = 1j*np.diag(U)@Db-1j*np.diag(U2)
    A[2][:nb, :nb] = -lam*I+2*Db/Re
    A[3][:nb, :nb] = -1j*np.diag(U)
    A[4][:nb, :nb] = -I/Re
    A[0][nb:, nb:] = lam*I-Db/Re; A[0][nb:, :nb] = 1j*beta*np.diag(U1)
    A[1][nb:, nb:] = 1j*np.diag(U); A[2][nb:, nb:] = I/Re
    for r in (0, N): A[0][r] = 0; A[0][r, r] = 1; [A[p].__setitem__(r, 0) for p in (1, 2, 3, 4)]
    A[0][1] = 0; A[0][1, :nb] = D[0]; A[0][N-1] = 0; A[0][N-1, :nb] = D[N]
    for p in (1, 2, 3, 4): A[p][1] = 0; A[p][N-1] = 0
    for r in (nb, nb+N): A[0][r] = 0; A[0][r, r] = 1; [A[p].__setitem__(r, 0) for p in (1, 2, 3, 4)]
    return A

def spatial_eigs(grid, prof, Re, omega, beta=0.0):
    """All finite alpha (companion linearisation).  Returns eigenvalues and (optionally) not the vectors."""
    A = polynomial_matrices(grid, prof, Re, omega, beta); n = A[0].shape[0]
    C0 = np.zeros((4*n, 4*n), complex); C1 = np.eye(4*n, dtype=complex)
    for i in range(3): C0[i*n:(i+1)*n, (i+1)*n:(i+2)*n] = np.eye(n)
    for p in range(4): C0[3*n:, p*n:(p+1)*n] = -A[p]
    C1[3*n:, 3*n:] = A[4]
    w = sl.eig(C0, C1, right=False); return w[np.isfinite(w) & (abs(w) < 20)]

def spatial_mode(grid, prof, Re, omega, beta=0.0, guess=None):
    """The TS-like spatial eigenvalue: closest to `guess` (complex alpha); default guess from the temporal problem
    (alpha_r from the temporal alpha at the same omega, alpha_i from Gaster)."""
    w = spatial_eigs(grid, prof, Re, omega, beta)
    if guess is None: guess = gaster_guess(grid, prof, Re, omega, beta)
    return w[np.argmin(abs(w-guess))]

def temporal_omega(grid, prof, Re, alpha, beta=0.0):
    lam, _ = Lin.most_unstable(grid, prof, Re, alpha, beta, crange=(0.05, 0.98)); return 1j*lam      # omega = i lambda

def group_velocity(grid, prof, Re, alpha, beta=0.0, h=1e-3):
    wp = temporal_omega(grid, prof, Re, alpha+h, beta).real; wm = temporal_omega(grid, prof, Re, alpha-h, beta).real
    return (wp-wm)/(2*h)

def gaster_guess(grid, prof, Re, omega, beta=0.0):
    """alpha_r such that omega_r(alpha_r)=omega (secant on the temporal branch), alpha_i = -omega_i / c_g."""
    a = omega/0.4
    for _ in range(30):
        w = temporal_omega(grid, prof, Re, a, beta); f = w.real-omega
        if abs(f) < 1e-10: break
        cg = group_velocity(grid, prof, Re, a, beta); a -= f/cg
    cg = group_velocity(grid, prof, Re, a, beta)
    return a-1j*(w.imag/cg)*(1.0)           # alpha_i = -omega_i/c_g  (omega_i = growth rate)

def n_factor_blasius(grid, prof, F, Re_start, Re_end, nR=40, beta_over_omega=0.0):
    """e^N amplification of a 2D wave of fixed reduced frequency F = omega nu / U^2 in Blasius flow.
    Re = Re_delta* = 1.72078 sqrt(Re_x); omega_{delta*} = omega delta*/U = F Re; dN = -alpha_i * 2 dRe / 1.72078^2
    (alpha_i in 1/delta*).  Returns (Re, N(Re), alpha_i(Re)); N is 0 at Re_start, amplification only counted where alpha_i<0
    (N may decrease past the neutral point).  Local parallel (e^N) theory: no non-parallel correction."""
    ds = 1.72078; Rs = np.linspace(Re_start, Re_end, nR); ai = np.zeros(nR); ar = np.zeros(nR); guess = None
    for i, R in enumerate(Rs):
        al = spatial_mode(grid, prof, R, F*R, 0.0, guess); guess = al; ai[i] = al.imag; ar[i] = al.real
    rate = -ai*2/ds**2
    N = np.concatenate([[0.0], np.cumsum(0.5*(rate[1:]+rate[:-1])*np.diff(Rs))])
    return Rs, N, ai
