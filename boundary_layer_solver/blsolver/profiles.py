"""Base flows U(y), U'(y), U''(y) for parallel-flow stability / transition calculations.

Length unit is chosen by each constructor and recorded in `.length_unit`.
Boundary layers: y is in units of the displacement thickness delta*, velocity in units of U_e,
so Re is Re_delta*.  Channel: half-height and centreline velocity.
`flux=True` means the mean flow is constrained to a fixed volume flux (channels);
`flux=False` means open (boundary layer, free stream fixed at y1).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.interpolate import UnivariateSpline

class Profile:
    def __init__(self, name, y0, y1, U, U1, U2, flux, length_unit, info=None):
        self.name = name; self.y0 = y0; self.y1 = y1
        self._U, self._U1, self._U2 = U, U1, U2
        self.flux = flux; self.length_unit = length_unit; self.info = info or {}
    def __call__(self, y):
        y = np.asarray(y, float)
        return self._U(y), self._U1(y), self._U2(y)
    def with_domain(self, y1):
        p = Profile(self.name, self.y0, y1, self._U, self._U1, self._U2, self.flux, self.length_unit, dict(self.info))
        return p

# ------------------------------------------------------------------ channel
def channel(y1=1.0):
    return Profile('plane Poiseuille', -1.0, 1.0, lambda y: 1-y**2, lambda y: -2*y, lambda y: -2*np.ones_like(y),
                   True, 'half-height; centreline velocity', {'flux': 4/3})

# ------------------------------------------------------------------ Falkner-Skan
def _fs_rhs(beta):
    def f(t, Y):
        return [Y[1], Y[2], -Y[0]*Y[2] - beta*(1-Y[1]**2)]
    return f

def _fs_shoot(beta, s, emax=40.0):
    sol = solve_ivp(_fs_rhs(beta), [0, emax], [0, 0, s], rtol=1e-11, atol=1e-13, dense_output=True)
    return sol

def falkner_skan(betaH=0.0, ymax=40.0):
    """Falkner-Skan similarity profile f''' + f f'' + betaH (1 - f'^2) = 0, f(0)=f'(0)=0, f'(inf)=1.
    betaH = 0 is Blasius; betaH>0 favourable (accelerating), betaH<0 adverse (decelerating) pressure gradient.
    Attached flow exists for betaH > -0.19884 (separation).
    y is in displacement-thickness units, U in free-stream units -> Re means Re_delta*."""
    if betaH <= -0.19884:
        raise ValueError("betaH must be > -0.19884 (attached flow)")
    emax = 40.0
    def g(s, tol=1e-9, thr=5e-4):
        e1 = lambda t, Y: Y[1]-1.0-thr; e1.terminal = True
        e2 = lambda t, Y: Y[2]-1e-9;   e2.terminal = True; e2.direction = -1
        sol = solve_ivp(_fs_rhs(betaH), [0, emax], [0, 0, s], rtol=tol, atol=tol*1e-2, events=(e1, e2))
        if sol.t_events[0].size: return 1.0       # overshoot: s too large
        if sol.t_events[1].size: return -1.0      # f'' died before f'=1: s too small
        return sol.y[1, -1]-1
    ss = np.linspace(0.02, 2.5, 60); gs = np.array([g(s, 1e-7) for s in ss]); idx = None
    for i in range(len(ss)-1):
        if gs[i]*gs[i+1] < 0: idx = i; break
    if idx is None: raise RuntimeError("shooting failed for betaH=%g" % betaH)
    s0 = brentq(lambda q: g(q, 1e-12, 1e-9), ss[idx], ss[idx+1], xtol=1e-15)
    sol = solve_ivp(_fs_rhs(betaH), [0, emax], [0, 0, s0], rtol=1e-12, atol=1e-14, dense_output=True)
    f_end, fp_end = sol.y[0, -1], sol.y[1, -1]
    ds = emax - f_end                                   # displacement thickness in eta units
    ee = np.linspace(0, emax, 20001)
    Y = sol.sol(ee)
    theta = np.trapezoid(Y[1]*(1-Y[1]), ee)             # momentum thickness (eta units)
    def prof(y):
        eta = np.clip(np.asarray(y, float)*ds, 0, emax)
        return sol.sol(eta)
    U = lambda y: prof(y)[1]
    U1 = lambda y: ds*prof(y)[2]
    U2 = lambda y: ds**2*(-prof(y)[0]*prof(y)[2] - betaH*(1-prof(y)[1]**2))
    info = {'betaH': betaH, 'fpp0': s0, 'delta_star_eta': ds, 'H': ds/theta,
            'wall_shear_per_dstar': ds*s0}
    name = 'Blasius' if betaH == 0 else 'Falkner-Skan betaH=%g' % betaH
    return Profile(name, 0.0, ymax, U, U1, U2, False, 'displacement thickness; free-stream velocity', info)

def blasius(ymax=40.0):
    return falkner_skan(0.0, ymax)

# ------------------------------------------------------------------ tabulated profile (wing, blade, measured, other code)
def from_table(y, U, ymax=None, noise=1e-7, name='tabulated', length_unit='user'):
    """Boundary-layer profile from data: y ascending from the wall (y[0]=0), U in free-stream units
    (U -> 1 outside the layer).  Length scale: give y in units of displacement thickness (then Re = Re_delta*),
    or any other length, and Re must be based on the same length.
    Derivatives come from a smoothing quintic spline whose fit tolerance is `noise` (rms error of U you accept:
    1e-7 for clean data, about the real measurement noise otherwise).  Check `info['rms_fit']`: it should be about `noise`.
    The accuracy of U'' (hence of the stability results) depends on the data: see tests/validate.py."""
    y = np.asarray(y, float); U = np.asarray(U, float)
    if np.any(np.diff(y) <= 0): raise ValueError("y must be strictly increasing")
    if abs(y[0]) > 1e-12: raise ValueError("y[0] must be 0 (the wall)")
    s = len(y)*noise**2
    sp = UnivariateSpline(y, U, k=5, s=s)
    ymax = y[-1] if ymax is None else ymax
    rms = float(np.sqrt(np.mean((sp(y)-U)**2)))
    dstar = float(np.trapezoid(1-U, y))
    theta = float(np.trapezoid(U*(1-U), y))
    info = {'rms_fit': rms, 'delta_star': dstar, 'theta': theta, 'H': dstar/theta,
            'U_wall': float(sp(0.0)), 'U_top': float(sp(y[-1]))}
    def ext(f, fill):
        return lambda yy: np.where(np.asarray(yy) <= y[-1], f(np.minimum(yy, y[-1])), fill)
    return Profile(name, 0.0, ymax, ext(sp, U[-1]), ext(sp.derivative(1), 0.0), ext(sp.derivative(2), 0.0),
                   False, length_unit, info)
