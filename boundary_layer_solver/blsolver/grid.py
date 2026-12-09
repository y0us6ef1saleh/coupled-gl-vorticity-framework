"""Chebyshev collocation grid on [y0, y1] (nodes ascending in y)."""
import numpy as np

def cheb(N):
    x = np.cos(np.pi*np.arange(N+1)/N)
    c = np.hstack([2, np.ones(N-1), 2])*(-1)**np.arange(N+1)
    X = np.tile(x, (N+1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1/c)/(dX + np.eye(N+1))
    D = D - np.diag(D.sum(1))
    return D, x

def clenshaw_curtis(N):
    th = np.pi*np.arange(N+1)/N
    v = np.ones(N-1); w = np.zeros(N+1)
    if N % 2 == 0:
        w[0] = w[N] = 1/(N**2-1)
        for k in range(1, N//2):
            v -= 2*np.cos(2*k*th[1:-1])/(4*k*k-1)
        v -= np.cos(N*th[1:-1])/(N**2-1)
    else:
        w[0] = w[N] = 1/N**2
        for k in range(1, (N-1)//2+1):
            v -= 2*np.cos(2*k*th[1:-1])/(4*k*k-1)
    w[1:-1] = 2*v/N
    return w

class Grid:
    """y[0]=y0 ... y[N]=y1 ; D, D2 are d/dy, d2/dy2 ; w are quadrature weights on [y0,y1].
    stretch=None : linear map (Chebyshev clustering at both ends only).
    stretch=a    : algebraic map y = y0 + a(1+xi)/(b-xi) (xi in [-1,1], b = 1+2a/(y1-y0)) that puts about half of the
                   nodes below y0 + a; use a ~ 2-4 (in units of the layer thickness) for boundary layers."""
    def __init__(self, N, y0, y1, stretch=None):
        D, x = cheb(N)
        self.N = N; self.y0 = y0; self.y1 = y1; self.nb = N+1; self.stretch = stretch
        w = clenshaw_curtis(N)
        if stretch is None:
            h = (y1-y0)/2
            self.y = y0 + (1-x)*h; dydx = -h*np.ones(N+1)          # xi = x descends while y ascends
        else:
            L = y1-y0; a = stretch; b = 1+2*a/L; xi = -x           # xi ascending
            self.y = y0 + a*(1+xi)/(b-xi)
            dydx = -a*(1+b)/(b-xi)**2                              # dy/dx with x=-xi
        self.D = D/dydx[:, None]
        self.D2 = self.D@self.D
        self.w = w*abs(dydx)
        self.I = np.eye(N+1)

    def xi_of_y(self, y):
        y = np.asarray(y, float)
        if self.stretch is None:
            h = (self.y1-self.y0)/2; return -(1-(y-self.y0)/h)       # xi = -x, x = 1-(y-y0)/h
        a = self.stretch; b = 1+2*a/(self.y1-self.y0); yp = y-self.y0
        return (b*yp-a)/(a+yp)

    def interp(self, f, ynew):
        """Spectral (barycentric Chebyshev) interpolation of nodal values f at the point(s) ynew."""
        N = self.N; j = np.arange(N+1); xi_nodes = -np.cos(np.pi*j/N)           # ascending xi at the nodes (xi = -x)
        wts = (-1.0)**j; wts[0] *= 0.5; wts[-1] *= 0.5
        wts = wts*(-1)**N                                                       # sign irrelevant, kept for symmetry
        scalar = np.isscalar(ynew) or np.ndim(ynew) == 0
        xi = np.atleast_1d(self.xi_of_y(ynew)); out = np.empty(len(xi), dtype=np.result_type(f, float))
        for i, x0 in enumerate(xi):
            d = x0-xi_nodes; k = np.where(abs(d) < 1e-14)[0]
            if len(k): out[i] = f[k[0]]
            else:
                t = wts/d; out[i] = (t@f)/t.sum()
        return out[0] if scalar else out
