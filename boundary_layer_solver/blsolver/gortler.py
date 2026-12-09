"""Parallel Goertler / centrifugal-instability eigenproblem for streamwise vortices (temporal, wave exp(i lam z + sigma t)).
Lengths scaled by L, velocity by U_ref, Re=U_ref L/nu. Sign convention (fixed by the Taylor-Couette test): y-direction force on the
perturbation is F_y = 2(kap*U - rot)*u with kap = +L/R_c if the centre of curvature lies on the -y side (y measured outward, e.g. inner
cylinder) and kap = -L/R for a concave wall with y pointing toward the centre of curvature (Goertler). rot = Omega_z (frame rotation about
the spanwise axis, in units U_ref/L); Coriolis gives F_y=-2*rot*u and +2*rot*v in the u-equation (vorticity U' -> U'-2*rot).
  sigma (D^2-lam^2) v = (D^2-lam^2)^2 v/Re - 2 lam^2 (kap U - rot) u
  sigma u             = (D^2-lam^2) u/Re - (U'-2 rot) v
Inviscid local limit: sigma^2 = -2 (kap U - rot)(U' - 2 rot)  (epicyclic/Rayleigh criterion, checked against Keplerian shearing box)."""
import numpy as np, scipy.linalg as sl

def cheb(N):
    x = np.cos(np.pi*np.arange(N+1)/N); c = np.hstack([2, np.ones(N-1), 2])*(-1)**np.arange(N+1)
    X = np.tile(x, (N+1, 1)).T; dX = X-X.T; D = np.outer(c, 1/c)/(dX+np.eye(N+1)); D -= np.diag(D.sum(1)); return D, x

def sigma_max(y, D, U, U1, lam, Re, kap, rot=0.0, nev=1, exclude=None):
    """Most unstable eigenvalue(s) sigma (real part max). y from D (cheb x mapped by caller). rot: Coriolis (spanwise-axis rotation)
    contributes -rot*U'*... handled through effective factor F = 2*kap*U + rot*(rot_over_U'?)"""
    N = len(y)-1; nb = N+1; I = np.eye(nb); D2 = D@D; L = D2-lam**2*I
    # Coriolis (rotation about z, flow in x, rolls in the (y,z) plane): u-eq of v gets +rot*(...)  -> effective: -2 lam^2 (kap*U + rot*... )
    K = np.zeros((2*nb, 2*nb)); A = np.zeros_like(K)
    K[:nb, :nb] = L/Re; K[:nb, nb:] = -np.diag(U1-2*rot)
    K[nb:, :nb] = -2*lam**2*np.diag(kap*U - rot); K[nb:, nb:] = (L@L)/Re
    A[:nb, :nb] = I; A[nb:, nb:] = L
    for r in (0, N): K[r] = 0; K[r, r] = 1; A[r] = 0
    for r in (nb, nb+N): K[r] = 0; K[r, r] = 1; A[r] = 0
    K[nb+1] = 0; K[nb+1, nb:] = D[0]; A[nb+1] = 0
    K[nb+N-1] = 0; K[nb+N-1, nb:] = D[N]; A[nb+N-1] = 0
    w = sl.eig(K, A, right=False); w = w[np.isfinite(w) & (abs(w) < 1e6)]
    if exclude is not None and len(exclude) > 0:
        w = np.array([z for z in w if np.min(np.abs(exclude-z)) > 1e-3*max(1, abs(z))])
    w = w[np.argsort(-w.real)]; return w[:nev]

def spurious(y, D, U, U1, lam, Re):
    """Spurious positive eigenvalues of the clamped-row formulation on a mapped grid: they are independent of the
    centrifugal/rotation parameter, so they are identified at kap=rot=0 (where the true spectrum is stable) and excluded."""
    w = sigma_max(y, D, U, U1, lam, Re, 0.0, nev=50); return w[w.real > 0]

# ---- steady (spatial) local Goertler problem on an arbitrary profile: lengths delta*, velocity Ue -------------------------------
def _spatial_P(y, D, U, U1, Re, lam, rot=0.0):
    n = len(y); N = n-1; I = np.eye(n); Z = np.zeros((n, n)); D2 = D@D; Lv = (D2-lam**2*I)/Re; il = 1j*lam
    P = np.block([[-Lv, np.diag(U1-2*rot), Z, Z], [2*rot*I, -Lv, Z, D], [Z, Z, -Lv, il*I], [Z, D, il*I, Z]]).astype(complex)
    K = np.zeros((4*n, 4*n), complex); K[n:2*n, :n] = -2*np.diag(U)
    Bx = np.zeros((4*n, 4*n), complex)
    for k in range(3): Bx[k*n:(k+1)*n, k*n:(k+1)*n] = np.diag(U)
    Bx[3*n:, :n] = I
    for k in range(3):
        for r in (k*n, k*n+N): P[r] = 0; P[r, r] = 1; K[r] = 0; Bx[r] = 0
    return P, K, Bx

def spatial_gamma(y, D, U, U1, Re, lam, kap, rot=0.0):
    """most unstable spatial growth rate gamma (per unit length) of a stationary Goertler vortex on the frozen profile; kap<0 concave (kap=-L/R)."""
    P, K, Bx = _spatial_P(y, D, U, U1, Re, lam, rot)
    w = sl.eig(P+kap*K, -Bx, right=False); w = w[np.isfinite(w) & (abs(w) < 5)]
    return w[np.argmax(w.real)].real if len(w) else np.nan

def neutral_G2_profile(y, D, U, U1, lam, rot_Re2=0.0, Re=1.0e3):
    """neutral G^2 = -kappa Re^2 (concave) of the frozen profile at spanwise wavenumber lam, from the stationary generalized eigenproblem;
    rot_Re2 = Re^2 * Omega*delta*/Ue (the rotation parameter 'Rh').  nan if no neutral point on kappa<0."""
    P, K, Bx = _spatial_P(y, D, U, U1, Re, lam, rot_Re2/Re**2)
    w = sl.eig(P, -K, right=False); w = w[np.isfinite(w) & (abs(w) < 1e9)]
    w = w[(abs(w.imag) < 1e-6*abs(w)) & (w.real < 0)]
    return (-w.real*Re**2).min() if len(w) else np.nan
