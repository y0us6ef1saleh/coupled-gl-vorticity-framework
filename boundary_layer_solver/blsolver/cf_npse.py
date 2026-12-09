"""Nonlinear PSE (NPSE) for STATIONARY crossflow vortices on an infinite-swept-wing boundary layer (extension of cf_pse.CFPSE).
Disturbance  u'(x,y,z) = sum_{k=-K..K} a_k(x,y) exp(i k (Theta(x) + beta z)),  a_{-k} = conj(a_k),  Theta' = Re(alpha),
true amplitude a_k = q_k(x,y) exp(-k Phi(x)),  Phi' = Im(alpha)  (q_k = shape function, fundamental normalised by int q_1^H dq_1/dx dy = 0).
Mean-flow distortion (u0,v0,w0)(x,y) (k = 0): boundary-layer-type equations linearised about the spline base flow + lagged quadratic terms,
  (U+u0) u0_x + (V+v0) u0_y + u0 U_x + v0 U_y - u0_yy/Re = F_u0,   (U+u0) w0_x + (V+v0) w0_y + u0 W_x + v0 W_y - w0_yy/Re = F_w0,   v0_y = -u0_x,
  F_0 = -2 Re sum_{k>=1} (conj(u_k).grad) u_k  (mean pressure variation neglected: boundary-layer approximation).
Harmonics k>=1: operator of CFPSE about the TOTAL mean flow (base + distortion), wavenumbers k*alpha, k*beta, forcing
  -sum_{k1+k2=k, k1,k2 != 0} (u_{k1}.grad) u_{k2}  (direct convolution = Galerkin truncation, no aliasing).  Picard iteration inside each step.
Units L = c/sqrt(Re_c), Re = sqrt(Re_c) as in cf_pse."""
import numpy as np
from .cf_pse import CFPSE

class CFNPSE(CFPSE):
    def __init__(self, bl, Ws, beta, K=3, **kw):
        super().__init__(bl, Ws, beta, **kw); self.K = K; self._mean = None
    def base(self, x):
        d = super().base(x)
        if self._mean is not None:
            m = self._mean; D = self.grid.D
            d['U'] = d['U']+m['u0']; d['V'] = d['V']+m['v0']; d['W'] = d['W']+m['w0']
            d['Uy'] = d['Uy']+D@m['u0']; d['Wy'] = d['Wy']+D@m['w0']
            d['Ux'] = d['Ux']+m['u0x']; d['Vx'] = d['Vx']+m['v0x']; d['Wx'] = d['Wx']+m['w0x']
        return d
    # ------------------------------------------------------------------ state
    def init_state(self, x0, alpha_guess, A0):
        self.x0 = x0; self._mean = None
        a, v = self.local_mode(x0, alpha_guess); n = self.nb
        i = np.argmax(abs(v[:n])); v = v/v[i]; v = v/np.abs(v[:n]).max()
        z = np.zeros(self.nb)
        q = {k: np.zeros(4*n, complex) for k in range(1, self.K+1)}; q[1] = v
        return dict(x=x0, q=q, alpha=a, Phi=-np.log(A0), mean=dict(u0=z.copy(), v0=z.copy(), w0=z.copy(), u0x=z.copy(), v0x=z.copy(), w0x=z.copy()))
    def true_u(self, st):
        n = self.nb; return {k: st['q'][k][:3*n].reshape(3, n)*np.exp(-k*st['Phi']) for k in range(1, self.K+1)}
    def amplitudes(self, st):
        U = self.true_u(st); n = self.nb
        urms = np.sqrt(sum(2*abs(U[k][0])**2 for k in U)); return dict(A1=np.abs(U[1][0]).max(), urms=urms.max(), u0=np.abs(st['mean']['u0']).max(), w0=np.abs(st['mean']['w0']).max(),
               harm=[np.abs(U[k][0]).max() for k in U])
    # ------------------------------------------------------------------ nonlinear convolution (true amplitudes)
    def _conv(self, Ut, dUx, k):
        """sum_{k1+k2=k, k1,k2!=0} (u_k1.grad) u_k2 for target k (>=0); Ut, dUx: dict j>=1 -> (3,n) complex (u,v,w), (d/dx u,v,w); returns (3,n) complex"""
        K = self.K; D = self.grid.D; beta = self.beta; out = np.zeros((3, self.nb), complex)
        def get(j, arr): return arr[j] if j > 0 else np.conj(arr[-j])
        for k1 in range(-K, K+1):
            k2 = k-k1
            if k1 == 0 or k2 == 0 or abs(k2) > K: continue
            u1 = get(k1, Ut); u2 = get(k2, Ut); dx2 = get(k2, dUx)
            for c in range(3):
                out[c] += u1[0]*dx2[c]+u1[1]*(D@u2[c])+u1[2]*(1j*k2*beta)*u2[c]
        return out
    # ------------------------------------------------------------------ mean-flow distortion at x+dx
    def _solve_mean(self, xn, dx, st_old_mean, cur_mean, F0):
        n = self.nb; N = self.N; D = self.grid.D; D2 = D@D; Re = self.Re0
        b = CFPSE.base(self, xn); U = b['U']; V = b['V']; Uy = b['Uy']; Ux = b['Ux']; Wy = b['Wy']; Wx = b['Wx']
        Ut = U+cur_mean['u0']; Vt = V+cur_mean['v0']; I = np.eye(n)
        # u0
        M = np.diag(Ut)/dx+np.diag(Vt)@D+np.diag(Ux)-D2/Re
        rhs = F0[0].real+Ut*st_old_mean['u0']/dx-cur_mean['v0']*Uy
        M[0] = 0; M[0, 0] = 1; rhs[0] = 0; M[N] = 0; M[N, N] = 1; rhs[N] = 0
        u0 = np.linalg.solve(M, rhs)
        # v0 from continuity: dv0/dy = -(u0-u0_old)/dx, v0(0)=0
        Dm = D.copy(); Dm[0] = 0; Dm[0, 0] = 1; r = -(u0-st_old_mean['u0'])/dx; r[0] = 0; v0 = np.linalg.solve(Dm, r)
        # w0
        M = np.diag(Ut)/dx+np.diag(Vt)@D-D2/Re
        rhs = F0[2].real+Ut*st_old_mean['w0']/dx-u0*Wx-v0*Wy
        M[0] = 0; M[0, 0] = 1; rhs[0] = 0; M[N] = 0; M[N, N] = 1; rhs[N] = 0
        w0 = np.linalg.solve(M, rhs)
        return dict(u0=u0, v0=v0, w0=w0, u0x=(u0-st_old_mean['u0'])/dx, v0x=(v0-st_old_mean['v0'])/dx, w0x=(w0-st_old_mean['w0'])/dx)
    # ------------------------------------------------------------------ one marching step
    def step(self, st, dx, tol=1e-9, maxit=30, nonlinear=True, relax=1.0):
        n = self.nb; N = self.N; K = self.K; xn = st['x']+dx
        q_old = st['q']; al = st['alpha']; q_cur = {k: v.copy() for k, v in q_old.items()}; mean_cur = {k: v.copy() for k, v in st['mean'].items()}; it = 0
        hist = []
        while True:
            it += 1; Phi = st['Phi']+al.imag*dx
            E = {k: np.exp(-k*Phi) for k in range(1, K+1)}
            Ut = {k: q_cur[k][:3*n].reshape(3, n)*E[k] for k in range(1, K+1)}
            dUx = {k: (1j*k*al*q_cur[k][:3*n].reshape(3, n)+(q_cur[k][:3*n].reshape(3, n)-q_old[k][:3*n].reshape(3, n))/dx)*E[k] for k in range(1, K+1)}
            if nonlinear:
                F0 = -2*sum(self._conv_mean_term(Ut, dUx, k) for k in range(1, K+1))
                mean_new = self._solve_mean(xn, dx, st['mean'], mean_cur, F0)
            else:
                mean_new = {k: np.zeros(n) for k in ('u0', 'v0', 'w0', 'u0x', 'v0x', 'w0x')}
            self._mean = mean_new if nonlinear else None
            qn = {}
            for k in range(1, K+1):
                A0, A1, A2, b = self.pieces(xn, beta=k*self.beta); B = self.Bmat(k*al, b)
                M = A0+k*al*A1+(k*al)**2*A2+B/dx; rhs = (B/dx)@q_old[k]
                if nonlinear:
                    f = -self._conv(Ut, dUx, k)/E[k]
                    for c in range(3): rhs[c*n:(c+1)*n] += f[c]
                    for c in range(3):
                        for r in (0, N): rhs[c*n+r] = 0
                qn[k] = np.linalg.solve(M, rhs)
            q1 = qn[1]; r1 = -1j*self.inner(q1, (q1-q_old[1])/dx)/self.inner(q1, q1)
            dq = max(np.abs(qn[k]-q_cur[k]).max() for k in qn); dm = max(np.abs(mean_new[k]-mean_cur[k]).max() for k in ('u0', 'v0', 'w0'))
            hist.append((abs(r1), dq, dm)); q_cur = qn; mean_cur = mean_new; al = al+relax*r1
            if (abs(r1) < tol and dq < 1e-8 and dm < 1e-10) or it >= maxit: break
        Phi = st['Phi']+al.imag*dx
        return dict(x=xn, q=q_cur, alpha=al, Phi=Phi, mean=mean_cur), it, hist
    def _conv_mean_term(self, Ut, dUx, k):
        """(conj(u_k).grad) u_k  (3,n) -> real part is half the mean of (u'.grad)u' contribution of the pair (k,-k) [F0 = -2 Re sum]"""
        D = self.grid.D; u = Ut[k]; dx = dUx[k]; ub = np.conj(u); out = np.zeros((3, self.nb))
        for c in range(3): out[c] = (ub[0]*dx[c]+ub[1]*(D@u[c])+ub[2]*(1j*k*self.beta)*u[c]).real
        return out
