import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np,time
from blsolver.gortler_march import *
Re0=100.0;lam=0.5;kap=-1.4e-4
m=March(N=60,ymax=40.0)
# (a) small-amplitude nonlinear march must reproduce the linear march
t=time.time()
n=m.nb;y=m.y;v=y**2*np.exp(-(y/2.5)**2);q=np.zeros(4*n,complex);q[n:2*n]=v;q[2*n:3*n]=-(m.D@v)/(1j*lam)
for k in range(3):
    for r in (k*n,k*n+m.N): q[r]=0
xs,E,um,ql=march(m,Re0,lam,kap,1.0,8.0,0.02,q0=q,every=10)
for A0 in (1e-6,):
    xs2,A1,U0,U2,Q=march_nl(m,Re0,lam,kap,1.0,8.0,0.02,A0,nm=2,every=10)
    vm0=abs(q[n:2*n]).max();pred=um[-1]*(A0/vm0);print("nonlinear(A0=%g): max|u1| end = %.4e, linear march scaled = %.4e, ratio %.5f; time %.0fs"%(A0,A1[-1],pred,A1[-1]/pred,time.time()-t))
    print("  mean distortion max|u0|=%.3e (expect ~A^2=%.1e), harmonic max|u2|=%.3e"%(U0[-1],A1[-1]**2,U2[-1]))
