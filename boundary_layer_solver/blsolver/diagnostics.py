"""Diagnostics: mode energies, amplitudes, independent nonlinear-term check, linearised growth-rate budget."""
import numpy as np

def mode_energy(sol, V, E, m):
    n, mm = m; k2 = (n*sol.alpha)**2+(mm*sol.beta)**2; v = V[m]; e = E.get(m, np.zeros_like(v)); w = sol.w; D = sol.D
    return 0.5/k2*(w@(abs(D@v)**2+k2*abs(v)**2)+w@abs(e)**2)

def amplitude(sol, V, m=(1, 1)):
    return abs(sol.amp(V, m))

def summary(sol, rec):
    """Rows of (t, |v11(y*)|, |v02(y*)| if present, max|dU|, E11, Estreak)."""
    rows = []
    for t, dU, V, E in rec:
        st = sum(mode_energy(sol, V, E, m) for m in V if m[0] == 0)
        rows.append((t, amplitude(sol, V), amplitude(sol, V, (0, 2)) if (0, 2) in V else 0.0, abs(dU).max(),
                     mode_energy(sol, V, E, (1, 1)), st))
    return np.array(rows)

def nonlinear_check(sol, dU, V, E, NXi=None, NZi=None):
    """Recompute the nonlinear term in *convective* form -(u.grad)u on an independent (larger) horizontal grid and compare
    with the rotational form used by the solver. Returns (relative difference, mean-flow forcing difference,
    energy transfer <u'.(u'.grad)u'>). The difference falls spectrally with N (wall-normal aliasing differs between forms)."""
    NXi = NXi or 2*sol.Nx; NZi = NZi or 2*sol.Nz; nb = sol.nb; D = sol.D
    ms = sol.modeset(V, E); C = {k: np.zeros((NXi, NZi, nb), complex) for k in 'uvw'}
    for (n, m), (kx, kz, v, e) in ms.items():
        k2 = kx*kx+kz*kz; Dv = D@v; u = 1j/k2*(kx*Dv-kz*e); ww = 1j/k2*(kz*Dv+kx*e)
        for k, val in zip('uvw', (u, v, ww)):
            C[k][n % NXi, m % NZi] += val
            if n > 0: C[k][(-n) % NXi, (-m) % NZi] += np.conj(val)
    kxg = np.fft.fftfreq(NXi, 1/NXi)*sol.alpha; kzg = np.fft.fftfreq(NZi, 1/NZi)*sol.beta
    ph = lambda Ck: np.fft.ifftn(Ck, axes=(0, 1)).real*NXi*NZi
    ddx = lambda Ck: 1j*kxg[:, None, None]*Ck; ddz = lambda Ck: 1j*kzg[None, :, None]*Ck
    ddy = lambda Ck: np.einsum('ij,xzj->xzi', D, Ck)
    Utot = sol.Ub+dU
    Cm = {k: C[k].copy() for k in 'uvw'}; Cm['u'][0, 0] += Utot
    uf = ph(C['u'])+Utot[None, None, :]; vf = ph(C['v']); wf = ph(C['w'])
    F = {}
    for k in 'uvw':
        conv = uf*ph(ddx(Cm[k]))+vf*ph(ddy(Cm[k]))+wf*ph(ddz(Cm[k]))
        F[k] = -np.fft.fftn(conv, axes=(0, 1))/(NXi*NZi)
    nlv, h0 = sol.nl(dU, V, E)
    err = ref = 0.0
    for (n, m) in sol.modes:
        kx = n*sol.alpha; kz = m*sol.beta; k2 = kx*kx+kz*kz
        fx, fy, fz = [F[k][n % NXi, m % NZi] for k in 'uvw']
        a = -k2*fy-D@(1j*kx*fx+1j*kz*fz); b = 1j*kz*fx-1j*kx*fz; A, B = nlv[(n, m)]
        err = max(err, abs(a-A)[2:-2].max(), abs(b-B)[1:-1].max()); ref = max(ref, abs(A).max(), abs(B).max())
    dh0 = abs(h0-F['u'][0, 0].real) if np.isscalar(h0) else abs(h0-F['u'][0, 0].real).max()
    up = ph(C['u']); vp = ph(C['v']); wp = ph(C['w']); tr = 0.0
    for k, f in zip('uvw', (up, vp, wp)):
        cc = up*ph(ddx(C[k]))+vp*ph(ddy(C[k]))+wp*ph(ddz(C[k])); tr += np.einsum('xzj,xzj,j->', f, cc, sol.w)/(NXi*NZi)
    return err/ref, dh0, tr

# ------------------------------------------------------------------ linearised wave-chain growth rate and budget
def _rhs_chain(sol, dU, Vb, Eb, pert):
    nlv, _ = sol.nl(dU, Vb, Eb, out_modes=pert); out = {}; N = sol.N
    for m in pert:
        Ai, B, Aei, Be, k2, L, Linv = sol.M[m]
        r = (L@L)@Vb[m]/sol.Re+nlv[m][0]; r = r.copy(); r[[0, 1, N-1, N]] = 0
        dv = Linv@r
        re = (L@Eb[m])/sol.Re+nlv[m][1]; re = re.copy(); re[[0, N]] = 0
        out[m] = (dv, re)
    return out

def chain_eigenvalue(sol, dU, streaks, pert, target_im, crange_tol=0.02):
    """Eigenvalue of the wave chain `pert` (linearised about U_b + dU and the fixed streak modes `streaks`
    = dict mode -> (v, eta)); the eigenvalue whose imaginary part is closest to target_im (|Re|<0.05)."""
    nb = sol.nb; n = len(pert); dim = 2*nb*n
    Vb = {m: np.zeros(nb, complex) for m in sol.modes}; Eb = {m: np.zeros(nb, complex) for m in sol.modes}
    for m, (v, e) in streaks.items(): Vb[m] = v.copy(); Eb[m] = e.copy()
    def f(x):
        V = {k: v.copy() for k, v in Vb.items()}; E = {k: v.copy() for k, v in Eb.items()}
        for i, m in enumerate(pert): V[m] = x[2*i*nb:(2*i+1)*nb]; E[m] = x[(2*i+1)*nb:(2*i+2)*nb]
        r = _rhs_chain(sol, dU, V, E, pert); return np.concatenate([np.concatenate([r[m][0], r[m][1]]) for m in pert])
    J = np.zeros((dim, dim), complex); d = 1e-7
    for j in range(dim):
        x = np.zeros(dim, complex); x[j] = d; J[:, j] = (f(x)-f(-x))/(2*d)
    lam = np.linalg.eigvals(J)
    ok = np.where((abs(lam.imag-target_im) < crange_tol) & (abs(lam.real) < 0.05))[0]
    if len(ok) == 0: ok = np.array([np.argmin(abs(lam.imag-target_im)+10*(abs(lam.real) > 0.05))])
    return lam[ok[np.argmax(lam[ok].real)]]

def growth_budget(sol, dU, V, E, pert=((1, 1), (1, 3), (1, 5)), target_im=None):
    """Linear growth rate of the wave chain on four bases:
       lam0 (profile only), lamU (+ mean-flow distortion), lamS (+ streaks (0,m)), lamfull (both).
    Differences dlam_X = lam_X - lam0 are the base-flow effects.  The *instantaneous growth rate of v11* from the run
    minus Re(lamfull) contains the direct nonlinear term plus the lag of the eigenshape; this function does not separate them."""
    pert = [m for m in pert if m in sol.M]
    streaks = {m: (V[m], E[m]) for m in V if m[0] == 0}
    ti = sol.lam0.imag if target_im is None else target_im
    z = np.zeros_like(dU)
    l0 = chain_eigenvalue(sol, z, {}, pert, ti)
    lU = chain_eigenvalue(sol, dU, {}, pert, ti)
    lS = chain_eigenvalue(sol, z, streaks, pert, ti)
    lF = chain_eigenvalue(sol, dU, streaks, pert, ti)
    return {'lam0': l0.real, 'lamU': lU.real, 'lamS': lS.real, 'lamfull': lF.real,
            'dU': lU.real-l0.real, 'dS': lS.real-l0.real, 'dfull': lF.real-l0.real, 'omega_full': lF.imag}

# ------------------------------------------------------------------ direct nonlinear term (separated from the eigenshape lag)
def _chain_eig_vec(sol, dU, streaks, pert, target_im, crange_tol=0.02):
    nb = sol.nb; n = len(pert); dim = 2*nb*n
    Vb = {m: np.zeros(nb, complex) for m in sol.modes}; Eb = {m: np.zeros(nb, complex) for m in sol.modes}
    for m, (v, e) in streaks.items(): Vb[m] = v.copy(); Eb[m] = e.copy()
    def f(x):
        V = {k: v.copy() for k, v in Vb.items()}; E = {k: v.copy() for k, v in Eb.items()}
        for i, m in enumerate(pert): V[m] = x[2*i*nb:(2*i+1)*nb]; E[m] = x[(2*i+1)*nb:(2*i+2)*nb]
        r = _rhs_chain(sol, dU, V, E, pert); return np.concatenate([np.concatenate([r[m][0], r[m][1]]) for m in pert])
    J = np.zeros((dim, dim), complex); d = 1e-7
    for j in range(dim):
        x = np.zeros(dim, complex); x[j] = d; J[:, j] = (f(x)-f(-x))/(2*d)
    lam, Vec = np.linalg.eig(J)
    ok = np.where((abs(lam.imag-target_im) < crange_tol) & (abs(lam.real) < 0.05))[0]
    if len(ok) == 0: ok = np.array([np.argmin(abs(lam.imag-target_im)+10*(abs(lam.real) > 0.05))])
    k = ok[np.argmax(lam[ok].real)]
    return lam[k], Vec[:, k]

def nonlinear_remainder(sol, dU, V, E, pert=((1, 1), (1, 3), (1, 5)), harmonics=((2, 0), (2, 2), (2, 4)), target_im=None, hsign=+1):
    """Direct nonlinear term nu_nl (the quantity of the channel paper's budget).
    The wave chain is replaced by A*phi, phi = eigenvector of the chain linearised about U_b+dU and the actual streaks,
    A = actual v11(y*) (modulus and phase); the harmonics `harmonics` are slaved (solved algebraically with the frequency
    of the wave); mean flow and streaks are the actual ones.  Then
        g1 = <v11, dv11/dt> / <v11, v11>   (growth rate of the wave at the eigenshape, with all nonlinear terms),
        nu_nl = Re(g1) - Re(lambda_full).
    The actual growth rate minus (lambda_full + nu_nl) is the lag of the eigenshape (the part C1 models with gamma).
    Returns dict(lamfull, g1, nu_nl, omega)."""
    pert = [m for m in pert if m in sol.M]; harm = [m for m in harmonics if m in sol.M]
    nb = sol.nb; N = sol.N; ys = sol.ystar
    streaks = {m: (V[m], E[m]) for m in V if m[0] == 0}
    ti = sol.lam0.imag if target_im is None else target_im
    lam, x = _chain_eig_vec(sol, dU, streaks, pert, ti)
    ph = V[(1, 1)]; A = sol.amp(V); phase = sol.grid.interp(V[(1, 1)], ys)/abs(A)
    x1 = sol.grid.interp(x[:nb], ys); x = x/x1*A*phase
    Vn = {m: (V[m].copy() if m[0] == 0 else np.zeros(nb, complex)) for m in sol.modes}
    En = {m: (E[m].copy() if m[0] == 0 else np.zeros(nb, complex)) for m in sol.modes}
    for i, m in enumerate(pert): Vn[m] = x[2*i*nb:(2*i+1)*nb].copy(); En[m] = x[(2*i+1)*nb:(2*i+2)*nb].copy()
    # slaved harmonics: time dependence exp(i n Omega t), Omega = Im(lam) (as in the channel analysis)
    Om = lam.imag; unk = [(m, 'v') for m in harm]+[(m, 'e') for m in harm if m[1] > 0]
    def setx(Vd, Ed, h):
        o = 0
        for m in harm: Vd[m] = h[o:o+nb].copy(); o += nb
        for m in harm:
            if m[1] > 0: Ed[m] = h[o:o+nb].copy(); o += nb
    def resid(h):
        Vd = {k: v.copy() for k, v in Vn.items()}; Ed = {k: v.copy() for k, v in En.items()}; setx(Vd, Ed, h)
        nlv, _ = sol.nl(dU, Vd, Ed, out_modes=harm); out = []
        for m in harm:
            Ai, B, Aei, Be, k2, L, Linv = sol.M[m]; lh = hsign*1j*m[0]*Om
            rv = lh*(L@Vd[m]) - ((L@L)@Vd[m]/sol.Re + nlv[m][0]); rv[[0]] = Vd[m][0]; rv[[N]] = Vd[m][N]
            rv[1] = (sol.D[0]@Vd[m]); rv[N-1] = (sol.D[N]@Vd[m]); out.append(rv)
        for m in harm:
            if m[1] > 0:
                Ai, B, Aei, Be, k2, L, Linv = sol.M[m]; lh = hsign*1j*m[0]*Om
                re = lh*Ed[m] - ((L@Ed[m])/sol.Re + nlv[m][1]); re[0] = Ed[m][0]; re[N] = Ed[m][N]; out.append(re)
        return np.concatenate(out)
    n = len(harm)*nb+sum(1 for m in harm if m[1] > 0)*nb
    h = np.zeros(n, complex)
    for it in range(3):
        R = resid(h)
        if it > 0 and np.linalg.norm(R) < 1e-12*max(1, np.linalg.norm(x)): break
        J = np.zeros((2*n, 2*n)); d = 1e-6
        for j in range(n):
            for k, p in enumerate((1.0, 1j)):
                hh = h.copy(); hh[j] += d*p; r = (resid(hh)-R)/d; J[:n, k*n+j] = r.real; J[n:, k*n+j] = r.imag
        s = np.linalg.solve(J, -np.concatenate([R.real, R.imag])); h = h+s[:n]+1j*s[n:]
    setx(Vn, En, h)
    d1 = _rhs_chain(sol, dU, Vn, En, [(1, 1)])[(1, 1)][0]; v = Vn[(1, 1)]
    g1 = (sol.w@(np.conj(v)*d1))/(sol.w@abs(v)**2)
    # same quantity measured at the point y* (the measure used for the 'actual' growth rate of the runs)
    g1p = (sol.grid.interp(d1, ys)/sol.grid.interp(v, ys)).real
    return {'lamfull': lam.real, 'g1': g1.real, 'nu_nl': g1.real-lam.real, 'omega': lam.imag, 'g1_point': g1p}

def chain_eigsystem(sol, dU, streaks, pert, target_im, crange_tol=0.02):
    """Eigenvalue, right eigenvector x (normalised so that v11(y*) = 1, complex) and left eigenvector psi (psi @ x = 1)
    of the wave chain linearised about U_b + dU and the fixed streaks."""
    nb = sol.nb; n = len(pert); dim = 2*nb*n
    Vb = {m: np.zeros(nb, complex) for m in sol.modes}; Eb = {m: np.zeros(nb, complex) for m in sol.modes}
    for m, (v, e) in streaks.items(): Vb[m] = v.copy(); Eb[m] = e.copy()
    def f(x):
        V = {k: v.copy() for k, v in Vb.items()}; E = {k: v.copy() for k, v in Eb.items()}
        for i, m in enumerate(pert): V[m] = x[2*i*nb:(2*i+1)*nb]; E[m] = x[(2*i+1)*nb:(2*i+2)*nb]
        r = _rhs_chain(sol, dU, V, E, pert); return np.concatenate([np.concatenate([r[m][0], r[m][1]]) for m in pert])
    J = np.zeros((dim, dim), complex); d = 1e-7
    for j in range(dim):
        x = np.zeros(dim, complex); x[j] = d; J[:, j] = (f(x)-f(-x))/(2*d)
    lam, Vec = np.linalg.eig(J)
    ok = np.where((abs(lam.imag-target_im) < crange_tol) & (abs(lam.real) < 0.05))[0]
    if len(ok) == 0: ok = np.array([np.argmin(abs(lam.imag-target_im)+10*(abs(lam.real) > 0.05))])
    k = ok[np.argmax(lam[ok].real)]
    Vi = np.linalg.inv(Vec); x1 = sol.grid.interp(Vec[:nb, k], sol.ystar)
    return lam[k], Vec[:, k]/x1, Vi[k]*x1
