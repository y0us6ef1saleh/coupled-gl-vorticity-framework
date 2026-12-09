import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import *
m=March(N=70,ymax=40.0);n=m.nb;y=m.y
Re0=100.0;lam=0.5;LR=1.4e-4;kap=-LR;xi1=40.0
def ic(kind):
    q=np.zeros(4*n,complex)
    if kind=='streak': q[:n]=y*np.exp(-(y/3)**2)
    else:
        v=y**2*np.exp(-(y/2.5)**2); q[n:2*n]=v; q[2*n:3*n]=-(m.D@v)/(1j*lam)
    for k in range(3):
        for r in (k*n,k*n+m.N): q[r]=0
    return q
out={}
for kind in ('streak','vortex'):
    xs,E,um,q=march(m,Re0,lam,kap,1.0,xi1,0.01,q0=ic(kind),every=50); out[kind]=(xs,E,um)
# local parallel prediction: int gamma_loc dx_L
xl=np.linspace(1.0,xi1,40);gl=[local_gamma(m,Re0,lam,kap,x) for x in xl]
Nloc=np.r_[0,np.cumsum(0.5*(np.real(gl[1:])+np.real(gl[:-1]))*np.diff(xl)*Re0)]
print("xi  G_x^2  G_c^2(local)  gamma_loc | marched ln(A/A0), A=sqrt(E): streak  vortex   | local int gamma dx")
from blsolver.gortler import sigma_max,spurious
from scipy.optimize import brentq
for i in range(0,40,3):
    x=xl[i];Gx2=LR*Re0**2
    U,U1=m.base_(x,Re0)[0],m.base_(x,Re0)[1];l=lam*np.sqrt(x)
    # neutral local G_L^2 in units of local L_x: use temporal solver on profile at xi (units L)
    ex=spurious(m.y,m.D,U,U1,lam,Re0)
    gc=brentq(lambda g2: sigma_max(m.y,m.D,U,U1,lam,Re0,-g2/Re0**2,exclude=ex)[0].real,1e-3,1e6,xtol=1e-7)  # G^2 = kap Re0^2 in x0-units
    xm=[np.argmin(abs(out[k][0]-x)) for k in out]
    r=[0.5*np.log(out[k][1][j]/out[k][1][0]) for k,j in zip(out,xm)]
    print("%5.2f %7.2f %8.2f %9.5f | %7.2f %7.2f | %7.2f"%(x,Gx2,gc,gl[i].real,r[0],r[1],Nloc[i]))
pickle.dump(dict(out=out,xl=xl,gl=gl,Nloc=Nloc),open('curv/march_e.pkl','wb'))
