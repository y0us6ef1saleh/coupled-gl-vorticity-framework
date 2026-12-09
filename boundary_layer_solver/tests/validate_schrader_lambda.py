"""Comparison with Schrader, Brandt & Zaki (2011, JFM) Sec. 2.4.2: at G_theta=3 the fastest steady Goertler mode is Lambda = (U lam_z/nu) sqrt(lam_z/R) = 250 (160-273 similar growth).
Lambda = G_theta (lam_z/theta)^{3/2}.  Our parallel spatial growth rate of the Blasius profile at G_theta=3 vs k*delta*."""
import sys; sys.path.insert(0,'.')
import numpy as np
from blsolver.gortler import spatial_gamma
from blsolver.gortler_march import March
m=March(N=70);U,U1=m.base(1.0,100.0)[0],m.base(1.0,100.0)[1];y=m.y
ds=np.trapezoid((1-U)[::-1],y[::-1]);th=np.trapezoid((U*(1-U))[::-1],y[::-1]);yy=y/ds;D=m.D*ds
ks=np.arange(0.3,1.81,0.05);out=[]
for Re in (500.,2000.):
    kap=-9*(ds/th)**3/Re**2;g=np.array([float(np.real(spatial_gamma(yy,D,U,U1/ds,Re,k,kap,0.0))) for k in ks]);kp=ks[g.argmax()]
    Lam=lambda k:3.0*(2*np.pi/k*ds/th)**1.5
    ok=ks[g>=0.85*g.max()]
    print('Re_d*=%g: peak k*delta*=%.2f -> Lambda=%.0f (published 250); gamma>=0.85 max for Lambda in [%.0f,%.0f] (published 160-273 similar)'%(Re,kp,Lam(kp),Lam(ok.max()),Lam(ok.min())))
