import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np,time
from blsolver.gortler_march import *
Re0=100.0;lam=0.5;G2=6.0;kap=-G2/Re0**2
m=March(N=60,ymax=40.0);m.frozen=True;n=m.nb;y=m.y
v=y**2*np.exp(-(y/2.5)**2);q=np.zeros(4*n,complex);q[n:2*n]=v;q[2*n:3*n]=-(m.D@v)/(1j*lam)
for k in range(3):
    for r in (k*n,k*n+m.N): q[r]=0
xs,E,um,ql=march(m,Re0,lam,kap,1.0,13.0,0.02,q0=q,every=50)    # relax to the dominant mode
print("linear mode established; local linear gamma =",local_gamma(m,Re0,lam,kap,1.0).real)
res=[]
for nm in (3,4,5):
  for A in (1e-5,0.02,0.04,0.08,0.12):
    xs,A1,U0,U2,Q=march_nl(m,Re0,lam,kap,13.0,15.0,0.02,A,nm=nm,q0=ql,every=5)
    # amplitude measure: max|u1| ; slope over last 60% of the span
    j=slice(len(xs)*2//5,None);g=np.polyfit(xs[j]*Re0,np.log(A1[j]),1)[0];res.append((nm,A,A1[-1],g))
  g0=[r for r in res if r[0]==nm and r[1]==1e-5][0][3]
  print("nm=%d gamma_lin(march)=%.6f"%(nm,g0))
  for r in res:
    if r[0]==nm and r[1]>1e-4: print("   A0=%.2f  A1=%.4f  growth=%.6f  beta_eff=(gamma-g)/A1^2 = %.4f"%(r[1],r[2],r[3],(g0-r[3])/r[2]**2))
pickle.dump(res,open('curv/nl_c.pkl','wb'))
