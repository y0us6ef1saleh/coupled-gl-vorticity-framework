import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import *
m=March(N=70,ymax=40.0); m.frozen=True
Re0=100.0;lam=0.5
for G2 in (6.0,20.0):
    kap=-G2/Re0**2; g=local_gamma(m,Re0,lam,kap,1.0)
    for dxi in (0.01,0.005):
        n=m.nb;y=m.y
        q0=np.zeros(4*n,complex);q0[:n]=np.exp(-(y/3)**2)*y
        xs,E,um,q=march(m,Re0,lam,kap,1.0,1.0+ (0.6*np.log(1e3)/ (2*g.real) /Re0 if g.real>0 else 1),dxi,q0=q0,every=5)
        # rate from last third of ln E
        sel=slice(2*len(xs)//3,None); r=np.polyfit(xs[sel]*Re0,0.5*np.log(E[sel]),1)[0]
        print("G^2=%5.1f dxi=%.3f  local spatial gamma=%.5f   marched rate=%.5f"%(G2,dxi,g.real,r))
