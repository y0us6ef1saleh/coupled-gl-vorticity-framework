"""Local spatial LST for a 3-D (collateral-free) parallel boundary layer U(y), W(y): wave exp(i(alpha x + beta z - omega t)).
Same (v, eta) quartic polynomial eigenproblem as spatial.py with the base spanwise velocity W added:
  v-eq:   [-i omega + i alpha U + i beta W] (D^2-k^2) v - i (alpha U'' + beta W'') v - (D^2-k^2)^2 v / Re = 0
  eta-eq: [-i omega + i alpha U + i beta W - (D^2-k^2)/Re] eta = -i (beta U' - alpha W') v   (same sign convention as spatial.py for the U part)
The v-equation is decoupled from eta (block triangular), so TS / crossflow eigenvalues come from the v-block alone."""
import numpy as np, scipy.linalg as sl
from . import spatial as Sp

def polynomial_matrices(grid, prof, Re, omega, beta):
    N = grid.N; nb = N+1; D2 = grid.D2; D = grid.D; I = grid.I
    U, U1, U2, W, W1, W2 = prof(grid.y); lam = -1j*omega; Db = D2-beta**2*I
    Lm = lam*I+1j*beta*np.diag(W)
    A = [np.zeros((2*nb, 2*nb), complex) for _ in range(5)]
    A[0][:nb, :nb] = Lm@Db-1j*beta*np.diag(W2)-(Db@Db)/Re
    A[1][:nb, :nb] = 1j*np.diag(U)@Db-1j*np.diag(U2)
    A[2][:nb, :nb] = -Lm+2*Db/Re
    A[3][:nb, :nb] = -1j*np.diag(U)
    A[4][:nb, :nb] = -I/Re
    A[0][nb:, nb:] = Lm-Db/Re; A[0][nb:, :nb] = 1j*beta*np.diag(U1)
    A[1][nb:, nb:] = 1j*np.diag(U); A[1][nb:, :nb] = -1j*np.diag(W1)
    A[2][nb:, nb:] = I/Re
    for r in (0, N): A[0][r] = 0; A[0][r, r] = 1; [A[p].__setitem__(r, 0) for p in (1, 2, 3, 4)]
    A[0][1] = 0; A[0][1, :nb] = D[0]; A[0][N-1] = 0; A[0][N-1, :nb] = D[N]
    for p in (1, 2, 3, 4): A[p][1] = 0; A[p][N-1] = 0
    for r in (nb, nb+N): A[0][r] = 0; A[0][r, r] = 1; [A[p].__setitem__(r, 0) for p in (1, 2, 3, 4)]
    return A

def spatial_eigs(grid, prof, Re, omega, beta=0.0):
    A = polynomial_matrices(grid, prof, Re, omega, beta); n = A[0].shape[0]
    C0 = np.zeros((4*n, 4*n), complex); C1 = np.eye(4*n, dtype=complex)
    for i in range(3): C0[i*n:(i+1)*n, (i+1)*n:(i+2)*n] = np.eye(n)
    for p in range(4): C0[3*n:, p*n:(p+1)*n] = -A[p]
    C1[3*n:, 3*n:] = A[4]
    w = sl.eig(C0, C1, right=False); return w[np.isfinite(w) & (abs(w) < 20)]
