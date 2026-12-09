"""Linear PSE for STATIONARY crossflow vortices on an infinite-swept-wing boundary layer (primitive variables u,v,w,p).
Base flow: chordwise BL (U,V)(x,y) of a blsolver.bl.BL object and the spanwise velocity W(x,y) from blsolver.swept.march_W (independence principle).
Disturbance q = qhat(x,y) exp(i int alpha dx + i beta z), omega = 0.  Units: L = c/sqrt(Re_c) (as in run_swept.py), Re = sqrt(Re_c) constant.
Linearised momentum: (U d/dx + V d/dy + W d/dz) q_i + u_j d_j(base)_i + grad p - lap q/Re; the only additions to the 2-D LPSE are i*beta*W on the
convective diagonal and the w-equation terms u W_x + v W_y.  p_x, qhat_xx and alpha_x are dropped as in LPSE.  frozen=x_f gives the PARALLEL base at x_f (V=0, no x-derivatives)."""
import numpy as np
from scipy.interpolate import CubicSpline
from .pse import LPSE

class CFPSE(LPSE):
    def __init__(self, bl, Ws, beta, frozen=None, **kw):
        kw.setdefault('N', bl.nb-1); super().__init__(bl.Re0, omega=0.0, beta=beta, **kw)
        self.bl = bl; self.x0 = bl.x0; self.frozen = frozen
        self.grid = bl.grid; self.N = bl.nb-1; self.nb = bl.nb
        X = np.array(bl.xs); Wa = np.array(Ws); self._Wspl = CubicSpline(X, Wa, axis=0)
        self._Wx = CubicSpline(X, np.gradient(Wa, X, axis=0, edge_order=2), axis=0)
    def base(self, x):
        xe = self.frozen if self.frozen is not None else x
        d = self.bl.at(xe); W = self._Wspl(xe); d = dict(d); d['W'] = W; d['Wy'] = self.grid.D@W; d['Re'] = self.Re0
        if self.frozen is not None:
            for k in ('V', 'Ux', 'Vx'): d[k] = 0*d['U']
            d['Wx'] = 0*W
        else: d['Wx'] = self._Wx(xe)
        return d
    def pieces(self, x, om=None, beta=None):
        A0, A1, A2, b = super().pieces(x, om=om, beta=beta); n = self.nb; N = self.N
        beta = self.beta if beta is None else beta; W = b['W']
        for k in range(3):
            for r in range(1, N): A0[k*n+r, k*n+r] += 1j*beta*W[r]
        for r in range(1, N):
            A0[2*n+r, 0*n+r] += b['Wx'][r]; A0[2*n+r, 1*n+r] += b['Wy'][r]
        self._b = b; return A0, A1, A2, b
