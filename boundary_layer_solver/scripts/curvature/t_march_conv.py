import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import *
Re0=100.0;lam=0.5;kap=-1.4e-4
for N,ym,dxi in [(70,40.0,0.01),(70,40.0,0.005),(100,40.0,0.01),(70,60.0,0.01)]:
    m=March(N=N,ymax=ym);n=m.nb;y=m.y
    v=y**2*np.exp(-(y/2.5)**2);q=np.zeros(4*n,complex);q[n:2*n]=v;q[2*n:3*n]=-(m.D@v)/(1j*lam)
    for k in range(3):
        for r in (k*n,k*n+N): q[r]=0
    xs,E,um,_=march(m,Re0,lam,kap,1.0,22.0,dxi,q0=q,every=int(round(0.5/dxi)))
    j=lambda x:np.argmin(abs(xs-x)); print(N,ym,dxi,"ln(A/A0) at xi=4,7,13,22:",[round(0.5*np.log(E[j(x)]/E[0]),3) for x in (4,7,13,22)],flush=True)
