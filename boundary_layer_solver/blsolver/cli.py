"""Command line:  python -m blsolver <profile|linear|critical|run|budget> ... (see README)"""
import argparse, pickle, sys, numpy as np
from . import profiles as P, linear as Lin, Grid, Solver, default_modes, diagnostics as Dg

def get_profile(a):
    if a.profile == 'blasius': return P.blasius(ymax=a.Y)
    if a.profile == 'fs': return P.falkner_skan(a.betaH, ymax=a.Y)
    if a.profile == 'channel': return P.channel()
    if a.profile == 'table':
        d = np.loadtxt(a.file, delimiter=',' if a.file.endswith('.csv') else None)
        return P.from_table(d[:, 0], d[:, 1], ymax=a.Y, noise=a.noise)
    raise SystemExit("unknown profile")

def main(argv=None):
    ap = argparse.ArgumentParser(prog='blsolver', description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    def common(p):
        p.add_argument('--profile', default='blasius', choices=['blasius', 'fs', 'channel', 'table'])
        p.add_argument('--betaH', type=float, default=0.0, help='Falkner-Skan pressure-gradient parameter (>-0.19884)')
        p.add_argument('--file', help='table profile: two columns y,U (y from 0, U->1); csv or whitespace')
        p.add_argument('--noise', type=float, default=1e-7, help='table profile: rms noise of U')
        p.add_argument('--Y', type=float, default=30.0, help='top of the computational domain (boundary layers)')
        p.add_argument('--N', type=int, default=120, help='Chebyshev intervals')
    p = sub.add_parser('profile'); common(p)
    p = sub.add_parser('linear', help='least stable mode at given Re, alpha, beta'); common(p)
    p.add_argument('--Re', type=float, required=True); p.add_argument('--alpha', type=float, required=True); p.add_argument('--beta', type=float, default=0.0)
    p = sub.add_parser('critical', help='critical Reynolds number of 2D waves'); common(p)
    p.add_argument('--Rlo', type=float, default=100.); p.add_argument('--Rhi', type=float, default=5000.)
    p = sub.add_parser('spatial', help='spatial eigenvalue alpha (complex) for real omega, beta'); common(p)
    p.add_argument('--Re', type=float, required=True); p.add_argument('--omega', type=float, required=True); p.add_argument('--beta', type=float, default=0.0)
    p = sub.add_parser('nfactor', help='e^N curve for a 2D wave at fixed reduced frequency F=omega*nu/U^2 (Blasius only)'); common(p)
    p.add_argument('--F', type=float, required=True); p.add_argument('--Rstart', type=float, required=True); p.add_argument('--Rend', type=float, required=True); p.add_argument('--nR', type=int, default=40)
    p = sub.add_parser('run', help='nonlinear oblique-wave run'); common(p)
    p.add_argument('--Re2d', type=float, required=True, help='Re of the equivalent 2D wave (= Re cos(theta))')
    p.add_argument('--k', type=float, required=True, help='2D wavenumber (= sqrt(alpha^2+beta^2))')
    p.add_argument('--theta', type=float, default=45.0); p.add_argument('--a0', type=float, default=1e-3)
    p.add_argument('--T', type=float, default=400.); p.add_argument('--nmax', type=int, default=2); p.add_argument('--mmax', type=int, default=14)
    p.add_argument('--dt', type=float, default=0.05); p.add_argument('--ystar', type=float, default=None)
    p.add_argument('--stretch', type=float, default=None); p.add_argument('--out', default='run.pkl')
    p.add_argument('--every', type=float, default=20.0)
    a = ap.parse_args(argv)
    prof = get_profile(a)
    if a.cmd == 'profile':
        print(prof.name, prof.info); return
    g = Grid(a.N, prof.y0, prof.y1 if prof.flux else a.Y)
    if a.cmd == 'linear':
        lam, v, e = Lin.eigenvector_v_eta(g, prof, a.Re, a.alpha, a.beta)
        print("lambda = %.8e %+.8ei   c = %.6f   (growth rate Re(lambda) = %.4e)" % (lam.real, lam.imag, -lam.imag/a.alpha, lam.real))
    elif a.cmd == 'spatial':
        from . import spatial as Sp
        al = Sp.spatial_mode(g, prof, a.Re, a.omega, a.beta); print("alpha = %.8f %+.8ei  (spatial amplification rate = %.4e)" % (al.real, al.imag, -al.imag))
    elif a.cmd == 'nfactor':
        from . import spatial as Sp
        if a.profile != 'blasius': raise SystemExit("nfactor uses the Blasius x-Re relation: --profile blasius")
        R, N, ai = Sp.n_factor_blasius(g, prof, a.F, a.Rstart, a.Rend, a.nR)
        print("Re_delta*   alpha_i    N"); [print("%8.1f  %+.4e  %.3f" % x) for x in zip(R, ai, N)]
    elif a.cmd == 'critical':
        R, al = Lin.critical_reynolds(g, prof, a.Rlo, a.Rhi); print("critical Re = %.2f at alpha = %.4f" % (R, al))
    elif a.cmd == 'run':
        sol = Solver.from_squire(prof, a.Re2d, a.k, a.theta, default_modes(a.nmax, a.mmax), N=a.N, y1=None if prof.flux else a.Y, dt=a.dt, stretch=a.stretch)
        print("Re=%.2f alpha=%.5f beta=%.5f modes=%d  (dealiased grid %dx%d)" % (sol.Re, sol.alpha, sol.beta, len(sol.modes), sol.Nx, sol.Nz))
        rec = sol.run(a.T, a.a0, ystar=a.ystar, record_every=a.every)
        pickle.dump({'rec': rec, 'par': dict(Re=sol.Re, alpha=sol.alpha, beta=sol.beta, ystar=sol.ystar, lam0=sol.lam0, N=a.N, Y=a.Y,
                     nmax=a.nmax, mmax=a.mmax, a0=a.a0, dt=a.dt, profile=prof.name)}, open(a.out, 'wb'))
        S = Dg.summary(sol, rec)
        print("   t     |v11(y*)|    |v02(y*)|    max|dU|      E11        Estreaks")
        for r in S[::max(1, len(S)//15)]: print("%6.0f  %.4e  %.4e  %.3e  %.3e  %.3e" % tuple(r))
        print("saved", a.out)

if __name__ == '__main__': main()
