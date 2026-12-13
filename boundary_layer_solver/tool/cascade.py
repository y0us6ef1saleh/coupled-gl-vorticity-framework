"""cascade.py - incompressible potential flow through a 2-D blade ROW (cascade) by a periodic Hess-Smith panel method, and the surface data
(Ue(s), curvature) needed by the boundary-layer tools.

Plane (x axial, y tangential), flow angles from the AXIAL direction, positive towards +y; pitch vector = i*gap.  Blade points ordered
lower-TE -> LE -> upper-TE (scripts/airfoil_stage1/panel.py convention).  Periodicity: each panel influence = the single-panel analytic
velocity (as in panel.py) + Gauss quadrature of the REGULAR remainder  (pi/h) cot(pi u/h) - 1/u  of the row kernel (h = i*gap).
The uniform stream U_inf is the vector MEAN of the far-upstream and far-downstream velocities (the vortex row adds -+Gamma/(2 gap)).
Not verified against published cascade data in the session that wrote it: see tests/validate_cascade.py for what was checked."""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'airfoil_stage1'))
import panel as PN

_GX, _GW = np.polynomial.legendre.leggauss(8)

def _rem(u, h):
    """regular remainder (pi/h)cot(pi u/h) - 1/u  (complex u, complex h), series for small |x|, x = pi u/h"""
    x = np.pi*u/h; out = np.empty_like(x, dtype=complex); sm = np.abs(x) < 0.2
    xs = x[sm]; out[sm] = (np.pi/h)*(-xs/3 - xs**3/45 - 2*xs**5/945 - xs**7/4725 - 2*xs**9/93555)
    xb = x[~sm]; out[~sm] = (np.pi/h)*(1/np.tan(xb)) - u[~sm]**-1
    return out

def _ccw_periodic(X, Y, gap, Uinf, periodic=True, keep=False):
    N = len(X)-1; dx = np.diff(X); dy = np.diff(Y); l = np.hypot(dx, dy); t = np.c_[dx, dy]/l[:, None]; nl = np.c_[-t[:, 1], t[:, 0]]; nout = -nl
    xm = 0.5*(X[1:]+X[:-1]); ym = 0.5*(Y[1:]+Y[:-1]); zm = xm+1j*ym; h = 1j*gap
    Vs = np.zeros((N, N, 2)); Vv = np.zeros((N, N, 2))
    zg = []  # quadrature nodes per panel
    for j in range(N):
        rx = xm-X[j]; ry = ym-Y[j]; xi = rx*t[j, 0]+ry*t[j, 1]; eta = rx*nl[j, 0]+ry*nl[j, 1]
        r1 = np.hypot(xi, eta); r2 = np.hypot(xi-l[j], eta)
        with np.errstate(all='ignore'):
            u = np.log(r1/r2)/(2*np.pi); v = (np.arctan2(eta, xi-l[j])-np.arctan2(eta, xi))/(2*np.pi)
        u[j] = 0.0; v[j] = -0.5
        # regular remainder: W = u - i v of a unit source spread over the panel
        s_ = 0.5*(_GX+1); zq = (X[j]+s_*dx[j])+1j*(Y[j]+s_*dy[j])
        Wr = np.zeros(N, complex)
        for k in range(len(_GX)):
            Wr += 0.5*_GW[k]*l[j]*_rem(zm-zq[k], h)/(2*np.pi)
        if not periodic: Wr = 0*Wr
        ur = Wr.real; vr = -Wr.imag                      # velocity components (x,y) of the remainder
        # panel-frame components of the remainder velocity are not needed: add in the global frame
        Vs[:, j, :] = (u[:, None]*t[j]+v[:, None]*nl[j]) + np.c_[ur, vr]
        Vv[:, j, :] = ((-v)[:, None]*t[j]+u[:, None]*nl[j]) + np.c_[-vr, ur]     # vortex = source rotated by +90 deg
    An = np.einsum('ijc,ic->ij', Vs, nout); Bn = np.einsum('ijc,ic->ij', Vv, nout).sum(1)
    At = np.einsum('ijc,ic->ij', Vs, t); Bt = np.einsum('ijc,ic->ij', Vv, t).sum(1)
    A = np.zeros((N+1, N+1)); rhs = np.zeros(N+1)
    A[:N, :N] = An; A[:N, N] = Bn; rhs[:N] = -(nout@Uinf)
    A[N, :N] = At[0]+At[N-1]; A[N, N] = Bt[0]+Bt[N-1]; rhs[N] = -((t[0]+t[N-1])@Uinf)
    sol = np.linalg.solve(A, rhs); sg = sol[:N]; g = sol[N]
    Vt = t@Uinf+At@sg+Bt*g
    out = dict(xm=xm, ym=ym, Vt=Vt, l=l, sigma=sg, gamma_per_len=g, X=X, Y=Y, t=t, nout=nout)
    if keep: out['Vs'] = Vs; out['Vv'] = Vv
    return out

def _induced(P, z, gap):
    """velocity (x,y) at complex point(s) z induced by the sources+vortex of the solved row P (periodic kernel, direct cot kernel)"""
    X, Y, l, sg, g = P['X'], P['Y'], P['l'], P['sigma'], P['gamma_per_len']; h = 1j*gap; z = np.atleast_1d(np.asarray(z, complex))
    W = np.zeros(len(z), complex); Wv = np.zeros(len(z), complex)
    dx = np.diff(X); dy = np.diff(Y)
    for j in range(len(l)):
        s_ = 0.5*(_GX+1)
        for k in range(len(_GX)):
            zq = (X[j]+s_[k]*dx[j])+1j*(Y[j]+s_[k]*dy[j]); u = z-zq
            K = (np.pi/h)/np.tan(np.pi*u/h)/(2*np.pi)
            W += 0.5*_GW[k]*l[j]*sg[j]*K
            Wv += 0.5*_GW[k]*l[j]*g*K
    # W = u-iv of the source part; vortex part: (u,v)->(-v,u)
    us, vs = W.real, -W.imag; uv, vv = Wv.real, -Wv.imag
    return us-vv, vs+uv

def cascade_flow(X, Y, gap, stagger_deg, inlet_angle_deg=None, Ux=1.0, Uy=0.0):
    """Blade (chord-normalised, x in [0,1]) with stagger (angle of the chord from AXIAL, positive towards +y), pitch `gap` (in chords).
    Either the far-upstream flow angle `inlet_angle_deg` (from axial) is imposed (axial velocity 1), or the mean stream (Ux,Uy) is.
    Returns dict: surface speed Vt/V1 along the input order, outlet angle, circulation, etc."""
    th = math.radians(stagger_deg); c, s = math.cos(th), math.sin(th)
    # rotate about the leading edge (origin) so the chord makes angle `stagger` with the axial direction; y positive towards +y
    Xr = X*c - Y*s; Yr = X*s + Y*c
    area = 0.5*np.sum(Xr[:-1]*Yr[1:]-Xr[1:]*Yr[:-1])
    flip = area < 0
    if flip: Xr, Yr = Xr[::-1], Yr[::-1]
    def solve(U): return _ccw_periodic(Xr, Yr, gap, np.asarray(U, float))
    if inlet_angle_deg is not None:
        # linear in U_inf: solve for the two unit streams, choose Uy so that far-upstream angle = inlet angle with Ux = 1
        zf_up = -40.0+0.0j
        P0 = solve([1.0, 0.0]); P1 = solve([0.0, 1.0])
        def far(P, U, xfar): u, v = _induced(P, xfar+0.5j*gap*0, gap); return np.array([U[0]+u[0], U[1]+v[0]])
        f0 = far(P0, [1.0, 0.0], zf_up); f1 = far(P1, [0.0, 1.0], zf_up)
        # far-up velocity = f0 + Uy*(f1-[0,0])*... : f(Uy) = f0 + Uy*(f1 - 0) with f1 including the Uy-stream response
        tan_t = math.tan(math.radians(inlet_angle_deg))
        # axial component = f0x + Uy f1x ; tangential = f0y + Uy f1y ; want tangential/axial = tan_t
        Uy = (tan_t*f0[0]-f0[1])/(f1[1]-tan_t*f1[0]); U = np.array([1.0, Uy])
    else: U = np.array([Ux, Uy], float)
    P = solve(U)
    up = far_state(P, U, gap, -40.0); dn = far_state(P, U, gap, +40.0)
    ang = lambda v: math.degrees(math.atan2(v[1], v[0]))
    a1, a2 = ang(up), ang(dn); V1 = float(np.hypot(*up)); V2 = float(np.hypot(*dn))
    Vt = P['Vt'] / V1
    if flip: Vt = -Vt[::-1]
    gam = float(np.sum(P['gamma_per_len']*P['l']))          # total circulation about the blade
    return dict(Vt=Vt, Vt_ccw=P['Vt']/V1, xm=P['xm'], ym=P['ym'], l=P['l'], X=Xr, Y=Yr, inlet_angle_deg=a1, outlet_angle_deg=a2, V1=V1, V2=V2,
                V2_over_V1=V2/V1, circulation=gam/V1, gap=gap, U=U, flipped=flip, panel=P)

def far_state(P, U, gap, xfar):
    u, v = _induced(P, np.array([xfar+0.37j*gap]), gap)
    return np.array([U[0]+u[0], U[1]+v[0]])

# ---------------------------------------------------------------- blade geometry (fallback when no coordinates are given)
def blade_coordinates(camber_deg=40.0, thickness=0.10, n=240):
    """Circular-arc camber line (turning `camber_deg`) + NACA-00xx thickness; chord 1, LE at origin.  lower-TE -> LE -> upper-TE."""
    b = np.linspace(0, np.pi, n//2+1); x = 0.5*(1-np.cos(b)); a4 = -0.1036
    yt = 5*thickness*(0.2969*np.sqrt(x)-0.1260*x-0.3516*x**2+0.2843*x**3+a4*x**4)
    ph = math.radians(camber_deg)
    if abs(ph) < 1e-6: yc = 0*x; dyc = 0*x
    else:
        R = 1/(2*math.sin(ph/2)); yc = np.sqrt(R**2-(x-0.5)**2)-math.sqrt(R**2-0.25); dyc = -(x-0.5)/np.sqrt(R**2-(x-0.5)**2)
    thc = np.arctan(dyc); xu = x-yt*np.sin(thc); yu = yc+yt*np.cos(thc); xl = x+yt*np.sin(thc); yl = yc-yt*np.cos(thc)
    return np.r_[xl[::-1], xu[1:]], np.r_[yl[::-1], yu[1:]]

def surfaces(res, n=400):
    """Split the solved blade into suction/pressure sides from the stagnation point.  Returns for each side: s (arc from stagnation / chord),
    Ue/V1, x(s), curvature kappa(s) (positive = CONCAVE wall as seen by the fluid), by smoothing splines through the panel data.
    Sides are named by the sign of the circulation-induced loading: the side with the larger peak speed is 'suction'."""
    from scipy.interpolate import UnivariateSpline
    X, Y = res['X'], res['Y']; Vt = res['Vt_ccw']; l = res['l']; xm, ym = res['xm'], res['ym']
    i0 = int(np.where(Vt > 0)[0][0]) if np.any(Vt > 0) and np.any(Vt <= 0) else int(np.argmin(np.abs(Vt)))
    f = Vt[i0-1]/(Vt[i0-1]-Vt[i0]); S = np.r_[0, np.cumsum(l)]; Sm = 0.5*(S[1:]+S[:-1]); Sst = Sm[i0-1]+f*(Sm[i0]-Sm[i0-1])
    zst = (xm[i0-1]+f*(xm[i0]-xm[i0-1]))+1j*(ym[i0-1]+f*(ym[i0]-ym[i0-1]))
    # CCW ordering: lower TE -> LE -> upper TE in the blade frame; Vt>0 along the order beyond i0 means flow runs to the upper-TE end
    sides = {}
    # curvature of the closed contour (CCW: positive curvature = convex as seen from outside); concave wall for the fluid = negative
    zc = X+1j*Y; Sc = S
    spx = UnivariateSpline(Sc, X, s=len(X)*1e-8, k=4); spy = UnivariateSpline(Sc, Y, s=len(Y)*1e-8, k=4)
    def kap(sv):
        x1, y1, x2, y2 = spx.derivative(1)(sv), spy.derivative(1)(sv), spx.derivative(2)(sv), spy.derivative(2)(sv)
        return (x1*y2-y1*x2)/(x1**2+y1**2)**1.5
    up = np.r_[0, Sm[i0:]-Sst]; Uup = np.r_[0, Vt[i0:]]; sup_abs = np.r_[Sst, Sm[i0:]]
    lo = np.r_[0, Sst-Sm[:i0][::-1]]; Ulo = np.r_[0, -Vt[:i0][::-1]]; slo_abs = np.r_[Sst, Sm[:i0][::-1]]
    out = {}
    for name, s_, U_, sa in (('upper_side', up, Uup, sup_abs), ('lower_side', lo, Ulo, slo_abs)):
        sa = np.clip(sa, Sc[0], Sc[-1]); k_ = -kap(sa)       # positive = concave for the fluid (contour is CCW, fluid outside)
        k_ = np.where(s_ == 0, k_[1] if len(k_) > 1 else 0.0, k_)
        out[name] = dict(s=s_, Ue=U_, x=np.interp(sa, Sc, X), y=np.interp(sa, Sc, Y), kappa=k_)
    pk = {k: float(np.max(v['Ue'])) for k, v in out.items()}
    out['suction'] = 'upper_side' if pk['upper_side'] >= pk['lower_side'] else 'lower_side'
    out['pressure'] = 'lower_side' if out['suction'] == 'upper_side' else 'upper_side'
    return out

def design_cascade(alpha_in, alpha_out, gap, thickness=0.10, n=240):
    """Circular-arc + thickness blade whose POTENTIAL-flow cascade (Kutta) turns `alpha_in` -> `alpha_out` (deg from axial). Stagger fixed at the mean
    flow angle; camber found by bisection. Returns dict(X,Y,stagger_deg,camber_deg,achieved_out_deg).  Mirrors the problem if the turning is towards +y."""
    from scipy.optimize import brentq
    mirror = (alpha_out > alpha_in)
    ai, ao = (-alpha_in, -alpha_out) if mirror else (alpha_in, alpha_out)
    stagger = 0.5*(ai+ao)
    def out(cam):
        X, Y = blade_coordinates(cam, thickness, n); r = cascade_flow(X, Y, gap, stagger, inlet_angle_deg=ai); return r['outlet_angle_deg']
    f = lambda cam: out(cam)-ao
    # Scan the camber upwards and bracket the FIRST sign change.  (Old code evaluated only the two ends 5 and 170 deg: at very large camber the computed outlet
    # angle wraps through +-90 deg (e.g. stagger -35: ... -78, -86, then +91 at 170), so both ends had the same sign and a reachable target such as an
    # axial-inlet nozzle with a 70 deg exit was rejected as "cannot reach".)  A jump > 60 deg between neighbouring scan points is treated as that wrap and ends the scan.
    cams = [5.0] + [c for c in np.arange(15.0, 171.0, 10.0)]; vals = []; lo = hi = None
    for c in cams:
        v = f(c)
        if vals and abs(v-vals[-1][1]) > 60.0: break
        vals.append((c, v))
        if len(vals) > 1 and vals[-2][1]*v <= 0: lo, hi = vals[-2][0], c; break
        if len(vals) == 1 and v == 0: lo, hi = c, c+1e-6; break
    if lo is None:
        rng = (vals[0][1]+ao, vals[-1][1]+ao)
        raise ValueError('cannot reach the outlet angle %.1f deg with a circular-arc blade at pitch/chord %.2f (outlet angle runs %.1f..%.1f deg for camber %g..%g deg in the frame with inlet %.1f deg; the scan stops where the potential-flow angle wraps through +-90 deg). Try a smaller pitch/chord, or give your own blade coordinates.'
                         % ((-ao if mirror else ao), gap, (-rng[0] if mirror else rng[0]), (-rng[1] if mirror else rng[1]), vals[0][0], vals[-1][0], alpha_in))
    cam = brentq(f, lo, hi, xtol=1e-3) if hi > lo+1e-5 else lo
    X, Y = blade_coordinates(cam, thickness, n)
    if mirror: Y = -Y; X = X
    st = -stagger if mirror else stagger
    return dict(X=X, Y=Y, stagger_deg=st, camber_deg=cam, achieved_out_deg=out(cam)*(-1 if mirror else 1), inlet_deg=alpha_in, gap=gap, mirrored=mirror)
