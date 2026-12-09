"""Landau-type saturation coefficients of the Goertler vortex on a frozen (locally parallel) Falkner-Skan profile, from short nonlinear marches
started on the established linear mode:  g(A) = gamma - (beta0 + beta2 A^2) A^2,  A = max|u1|, lengths L0 (x0-based), Re0 given."""
import numpy as np
from .gortler_march import March, march, march_nl, local_gamma
from .gortler import sigma_max, spurious
from scipy.optimize import brentq

def neutral_G2(m, lam, Re0=1.0):
    U,U1=m.base(1.0,Re0)[0],m.base(1.0,Re0)[1];ex=spurious(m.y,m.D,U,U1,lam,Re0)
    return brentq(lambda g2: sigma_max(m.y,m.D,U,U1,lam,Re0,-g2/Re0**2,rot=m.rot,exclude=ex)[0].real,1e-3,1e6,xtol=1e-9)

def landau(fsm,rot,lam,ratio,Re0=100.0,N=60,amps=(0.02,0.04,0.08),nm=3,span=2.0,dxi=0.02):
    m=March(N=N,ymax=40.0);m.frozen=True;m.fsm=fsm;m.rot=rot;n=m.nb;y=m.y
    Gc2=neutral_G2(m,lam,Re0);kap=-ratio*Gc2/Re0**2
    v=y**2*np.exp(-(y/2.5)**2);q=np.zeros(4*n,complex);q[n:2*n]=v;q[2*n:3*n]=-(m.D@v)/(1j*lam)
    for k in range(3):
        for r in (k*n,k*n+m.N): q[r]=0
    g_loc=local_gamma(m,Re0,lam,kap,1.0).real
    xs,E,um,ql=march(m,Re0,lam,kap,1.0,1.0+max(5.0,1.5/(max(g_loc,1e-5)*Re0)),dxi,q0=q,every=100)   # relax onto the dominant mode
    def rate(A):
        xs_,A1,U0,U2,Q=march_nl(m,Re0,lam,kap,1.0,1.0+span,dxi,A,nm=nm,q0=ql,every=5)
        j=slice(len(xs_)*2//5,None);return np.polyfit(xs_[j]*Re0,np.log(A1[j]),1)[0],A1[-1]
    g0,_=rate(1e-5);out=[rate(A) for A in amps];A1=np.array([o[1] for o in out]);g=np.array([o[0] for o in out])
    b=(g0-g)/A1**2;P=np.polyfit(A1**2,b,1)
    u,vv,w=ql[:n],ql[n:2*n],ql[2*n:3*n];om=abs(m.D@w-1j*lam*vv).max()/abs(u).max()
    return dict(fsm=fsm,rot=rot,lam=lam,ratio=ratio,Gc2=Gc2,gamma=g0,gamma_local=g_loc,beta0=P[1],beta2=P[0],om_over_u=om,betaVS=P[0]/om**2)

def landau_channels(fsm,rot,lam,ratio,Re0=100.0,N=60,amps=(0.02,0.04,0.08),nm=3,span=2.0,dxi=0.02,ymean_top=None):
    """Landau coefficients split by channel (full / mean-flow-distortion only / harmonics only) and the mean-square wave vorticity per A^2
    (definition used in the user's C2 document: <|w'|^2> = mean over the layer of |curl u'|^2 of the unit-|A| wave, here A = max|u1|, field = Re[q e^{i theta}])."""
    m=March(N=N,ymax=40.0);m.frozen=True;m.fsm=fsm;m.rot=rot;n=m.nb;y=m.y
    Gc2=neutral_G2(m,lam,Re0);kap=-ratio*Gc2/Re0**2
    v=y**2*np.exp(-(y/2.5)**2);q=np.zeros(4*n,complex);q[n:2*n]=v;q[2*n:3*n]=-(m.D@v)/(1j*lam)
    for k in range(3):
        for r in (k*n,k*n+m.N): q[r]=0
    g_loc=local_gamma(m,Re0,lam,kap,1.0).real
    xs,E,um,ql=march(m,Re0,lam,kap,1.0,1.0+max(5.0,1.5/(max(g_loc,1e-5)*Re0)),dxi,q0=q,every=100)
    out={}
    for ch in ('full','mean','harm'):
        def rate(A):
            xs_,A1,U0,U2,Q=march_nl(m,Re0,lam,kap,1.0,1.0+span,dxi,A,nm=nm,q0=ql,every=5,channel=ch)
            j=slice(len(xs_)*2//5,None);return np.polyfit(xs_[j]*Re0,np.log(A1[j]),1)[0],A1[-1]
        g0,_=rate(1e-5);o=[rate(A) for A in amps];A1=np.array([a[1] for a in o]);g=np.array([a[0] for a in o])
        b=(g0-g)/A1**2;P=np.polyfit(A1**2,b,1);out[ch]=(P[1],P[0])
    # wave vorticity of the established mode, normalised to max|u|=1: omega = curl u' (x-derivative neglected in omega_y,omega_z as in the boundary-region scaling)
    u,vv,w=ql[:n],ql[n:2*n],ql[2*n:3*n];sc=abs(u).max();u,vv,w=u/sc,vv/sc,w/sc
    wx=m.D@w-1j*lam*vv; wy=1j*lam*u; wz=-(m.D@u)      # omega_x = w_y - v_z ; omega_y = u_z - w_x ; omega_z = v_x - u_y
    W2=abs(wx)**2+abs(wy)**2+abs(wz)**2
    top=ymean_top if ymean_top else 6.0*np.trapezoid((1-m.base(1.0,Re0)[0])[::-1],y[::-1])   # layer thickness ~ 6 delta*
    sel=y<=top; Wmean=np.trapezoid(W2[sel][::-1],y[sel][::-1])/top
    return dict(channels=out,W2_mean=Wmean,W2_wx=np.trapezoid((abs(wx)**2)[sel][::-1],y[sel][::-1])/top,top=top,gamma=g0,Gc2=Gc2)
