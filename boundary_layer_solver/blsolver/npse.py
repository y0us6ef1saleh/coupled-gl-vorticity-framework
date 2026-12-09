"""Nonlinear parabolised stability equations (NPSE) for the Blasius boundary layer, primitive variables.

Disturbance  q = sum_{h,k} qhat_{h,k}(x,y) exp(i h Theta(x) - i h omega t + i k beta z) exp(-|h| Phi(x)),   Theta' = Re(alpha), Phi' = Im(alpha),
(h,k) integer, qhat_{-h,-k} = conj(qhat_{h,k}), reflection z -> -z: u,v,p even and w odd in k.  Mode amplitudes carry exp(-|h|Phi) so the
nonlinear products are formed with true amplitudes; the shape functions are normalised only through the fundamental,
int qhat_1^H d qhat_1/dx dy = 0, by iterating alpha (as in LPSE).  The mean-flow distortion (0,0) solves a parabolic boundary-layer-type
system for (u,v) (pressure and spanwise velocity absent).  Nonlinear terms are the exact (u.grad)u of the disturbance, evaluated pseudo-spectrally in
(Theta, z) with 3/2 dealiasing and lagged by the outer (Picard) iteration of each step.  p_x, qhat_xx and alpha_x are dropped, as in LPSE.
"""
import numpy as np
from .pse import LPSE, DSTAR

class NPSE(LPSE):
    def __init__(self, Re0, F=None, omega=None, beta=0.0, H=3, K=0, modes=None, nonlinear=True, **kw):
        super().__init__(Re0, F=F, omega=omega, beta=beta, **kw)
        self.H = H; self.K = K; self.nonlinear = nonlinear
        if modes is None:                          # 2-D: (h,0); oblique (K>0): fundamental (1,+-1): parity h+k even
            modes = [(h, k) for h in range(0, H+1) for k in range(0, K+1) if (K == 0 and k == 0) or (K > 0 and (h+k) % 2 == 0)]
        self.modes = [m for m in modes]
        self.Mt = 1
        while self.Mt < 3*H+1: self.Mt *= 2
        self.Mz = 1
        while self.Mz < 3*K+1: self.Mz *= 2
        self._cache = {}

    # ---------------------------------------------------------- state: dict mode -> qhat (4n), (0,0) -> (u,v) packed in 4n slots with p,w = 0
    def zero_state(self):
        return {m: np.zeros(4*self.nb, complex) for m in self.modes}

    def _full(self, st, alpha, Phi, dst=None):
        """true-amplitude spectral arrays U[c][h,k,:] (c=u,v,w), c-derivative-x array dUx, for h=-H..H, k=-K..K (as dict -> padded array)"""
        n = self.nb; H, K = self.H, self.K
        S = np.zeros((3, 2*H+1, 2*K+1, n), complex); Sx = np.zeros_like(S)
        for (h, k), q in st.items():
            f = np.exp(-abs(h)*Phi)
            for kk, sg in ((k, 1.0), (-k, -1.0)):
                if k == 0 and kk != k: continue
                qq = q[:3*n].reshape(3, n).copy(); qq[2] *= sg        # w odd under reflection
                dq = np.zeros_like(qq) if dst is None else dst[(h, k)][:3*n].reshape(3, n).copy()
                if dst is not None: dq[2] *= sg
                sxv = f*(1j*h*alpha*qq+dq)
                S[:, H+h, K+kk] = f*qq; Sx[:, H+h, K+kk] = sxv
                if h != 0 or kk != 0:
                    S[:, H-h, K-kk] = np.conj(S[:, H+h, K+kk]); Sx[:, H-h, K-kk] = np.conj(Sx[:, H+h, K+kk])
        return S, Sx

    def _nl(self, st, alpha, Phi, dst):
        """N_c(h,k) = (u.grad u_c) for retained modes, scaled back by exp(+|h|Phi): returns dict mode -> (3,n)"""
        n = self.nb; H, K, Mt, Mz = self.H, self.K, self.Mt, self.Mz; D = self.grid.D; beta = self.beta
        S, Sx = self._full(st, alpha, Phi, dst)
        def phys(A):
            P = np.zeros((Mt, Mz, n), complex)
            for h in range(-H, H+1):
                for k in range(-K, K+1): P[h % Mt, k % Mz] = A[H+h, K+k]
            return np.fft.ifft2(P, axes=(0, 1))*Mt*Mz
        kk = np.arange(-K, K+1)[None, None, :, None]
        Sy = np.einsum('ij,chkj->chki', D, S); Sz = 1j*kk*beta*S
        u, v, w = [phys(S[c]) for c in range(3)]
        out = np.zeros((3, Mt, Mz, n), complex)
        for c in range(3):
            out[c] = u*phys(Sx[c])+v*phys(Sy[c])+w*phys(Sz[c])
        res = {}
        for (h, k) in self.modes:
            f = np.exp(abs(h)*Phi); r = np.zeros((3, n), complex)
            for c in range(3):
                F = np.fft.fft2(out[c], axes=(0, 1))/(Mt*Mz)
                r[c] = F[h % Mt, k % Mz]*f
            res[(h, k)] = r
        return res

    # ---------------------------------------------------------- linear operators for each mode at station x (cached by (x,mode))
    def _lin(self, x, h, k):
        A0, A1, A2, b = self.pieces(x, om=h*self.omega, beta=k*self.beta)
        return A0, A1, A2, b

    def _solve_mode(self, x, dx, mode, alpha, qprev, forcing):
        h, k = mode; n = self.nb
        A0, A1, A2, b = self._lin(x, h, k); ah = h*alpha
        B = self.Bmat(ah, b)
        M = A0+ah*A1+ah**2*A2+B/dx
        rhs = (B/dx)@qprev
        if forcing is not None:
            for c in range(3):
                f = -forcing[c].copy(); f[0] = 0; f[-1] = 0                  # no forcing on boundary rows (Dirichlet)
                rhs[c*n:(c+1)*n] += f
        if h == 0 and k == 0:                    # mean-flow distortion: unknown (u,v) only
            Mi = np.zeros((2*n, 2*n), complex); idx = np.r_[0:n, n:2*n]
            Mi = M[np.ix_(np.r_[0:2*n], np.r_[0:2*n])].copy(); r = np.concatenate([rhs[:n], rhs[n:2*n]])
            cont = M[3*n:4*n][:, :2*n].copy(); rc = rhs[3*n:4*n].copy()     # continuity rows for (u,v)
            Mi[n:2*n] = cont; r[n:2*n] = rc                                # replace v-momentum rows by continuity
            Mi[n] = 0; Mi[n, n] = 1; r[n] = 0                              # v(wall) = 0 (replaces continuity at node 0)
            sol = np.linalg.solve(Mi, r); q = np.zeros(4*n, complex); q[:2*n] = sol
            return q
        q = np.linalg.solve(M, rhs)
        if h == 0 and k > 0:                     # steady spanwise-periodic mode: u,v,p real, w imaginary (reflection + reality)
            q = q.copy(); q[:n] = q[:n].real; q[n:2*n] = q[n:2*n].real; q[3*n:] = q[3*n:].real; q[2*n:3*n] = 1j*q[2*n:3*n].imag
        return q

    def step(self, st, alpha, Phi, x, dx, tol=1e-11, maxouter=30, verbose=False, relax=1.0):
        """advance all modes from x to x+dx; returns new state, alpha, Phi, number of outer iterations"""
        n = self.nb; xn = x+dx; fund = (1, 0) if self.K == 0 else (1, 1)
        new = {m: v.copy() for m, v in st.items()}; a = alpha; Phin = Phi+dx*alpha.imag
        for it in range(1, maxouter+1):
            Phin = Phi+0.5*dx*(alpha.imag+a.imag)
            dst = {m: (new[m]-st[m])/dx for m in st}
            F = self._nl(new, a, Phin, dst) if self.nonlinear else {m: None for m in st}
            # fundamental(s): alpha by secant on the normalisation integral
            def solve_f(al):
                return self._solve_mode(xn, dx, fund, al, st[fund], F[fund])
            def resid(al):
                q = solve_f(al); return -1j*self.inner(q, (q-st[fund])/dx)/self.inner(q, q), q
            r0, q0 = resid(a); a0, g0 = a, r0; a1 = a+r0; r1, q1 = resid(a1); k = 0
            while abs(r1) > tol and k < 30:
                den = r1-g0; a2 = a1-r1*(a1-a0)/den if abs(den) > 0 else a1+r1
                a0, g0, a1 = a1, r1, a2; r1, q1 = resid(a1); k += 1
            anew = a1
            newq = {m: v.copy() for m, v in new.items()}; newq[fund] = q1
            for m in self.modes:
                if m == fund: continue
                newq[m] = self._solve_mode(xn, dx, m, anew, st[m], F[m]) if (m[0] > 0 or m[1] > 0 or m == (0, 0)) else st[m]
            dq = max(np.linalg.norm(newq[m]-new[m]) for m in self.modes)/max(np.linalg.norm(newq[fund]), 1e-300)
            da = abs(anew-a)
            if relax != 1.0:
                newq = {m: new[m]+relax*(newq[m]-new[m]) for m in newq}; anew = a+relax*(anew-a)
            new = newq; a = anew
            if verbose: print(it, dq, da)
            if dq < tol*100 and da < tol: break
            if not self.nonlinear: break
        Phin = Phi+0.5*dx*(alpha.imag+a.imag)
        self.last_converged = (dq < tol*100 and da < tol) or not self.nonlinear
        return new, a, Phin, it

    def march(self, x_end, dx, st0, alpha0, **kw):
        x = self.x0; st = st0; a = alpha0; Phi = 0.0
        out = dict(x=[x], alpha=[a], Phi=[Phi], st=[st], its=[], conv=[])
        for i in range(int(round((x_end-self.x0)/dx))):
            st, a, Phi, it = self.step(st, a, Phi, x, dx, **kw); x = self.x0+(i+1)*dx
            out['x'].append(x); out['alpha'].append(a); out['Phi'].append(Phi); out['st'].append(st); out['its'].append(it); out['conv'].append(self.last_converged)
        for k in ('x', 'alpha', 'Phi', 'its', 'conv'): out[k] = np.array(out[k])
        return out

    def amplitudes(self, out, mode=None, comp=0):
        """true max_y |u_h| (or comp) along the march for every retained mode"""
        n = self.nb; res = {}
        for m in self.modes:
            res[m] = np.array([abs(s[m][comp*n:(comp+1)*n]).max()*np.exp(-abs(m[0])*P) for s, P in zip(out['st'], out['Phi'])])
        return res

    def init_fund(self, guess, A0):
        a, q = self.init_local(guess); q = q*A0/np.abs(q[:self.nb]).max()
        st = self.zero_state(); fund = (1, 0) if self.K == 0 else (1, 1); st[fund] = q
        return a, st
