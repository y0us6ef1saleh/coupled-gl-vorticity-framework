import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np,time
from blsolver.gortler_march import *
Re0=100.0;lam=0.5
m=March(N=60,ymax=40.0)
# quadratic scaling of mean distortion
r={}
for A0 in (1e-6,1e-5):
    xs,A1,U0,U2,Q=march_nl(m,Re0,lam,-1.4e-4,1.0,6.0,0.02,A0,nm=2,every=10); r[A0]=(A1[-1],U0[-1],U2[-1])
print("mean distortion scaling u0/A1^2:",[r[a][1]/r[a][0]**2 for a in r]," harmonic u2/A1^2:",[r[a][2]/r[a][0]**2 for a in r])
# frozen parallel saturation (Landau): G^2=6 -> gamma=0.00383
m.frozen=True; kap=-6.0/Re0**2
for nm in (2,3):
    t=time.time();xs,A1,U0,U2,Q=march_nl(m,Re0,lam,kap,1.0,1.0+ 12.0 if False else 41.0,0.04,2e-4,nm=nm,every=25)
    g=np.gradient(np.log(A1),xs*Re0)
    print("nm=%d (%.0fs): xi, A1, d lnA/dx, u0, u2:"%(nm,time.time()-t))
    for i in range(0,len(xs),max(1,len(xs)//12)): print("  %6.1f %.4e %.5f %.3e %.3e"%(xs[i],A1[i],g[i],U0[i],U2[i]))
    pickle.dump(dict(xs=xs,A1=A1,U0=U0,U2=U2),open('curv/nl_b_nm%d.pkl'%nm,'wb'))
