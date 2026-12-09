import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import *
m=March(N=70,ymax=40.0);Re0=100.0;lam=0.5;kap=-1.4e-4
xis=np.linspace(2.0,30.0,29);r=modal_projection(m,Re0,lam,kap,xis)
g=np.array([x[1] for x in r]);d=np.array([x[2] for x in r]);S=np.array([x[3] for x in r])
cum=lambda f:np.r_[0,np.cumsum(0.5*(f[1:]+f[:-1])*np.diff(xis)*Re0)]
Nl=cum(g.real)+np.log(S);Np=cum((g+d).real)+np.log(S)
print("xi   gamma_loc   delta(proj corr.)   int gamma   int(gamma+delta)  | marched (vortex IC / streak IC) ln A")
dd=pickle.load(open('curv/march_e.pkl','rb'));o=dd['out']
for i in range(0,29,3):
    x=xis[i];vals=[]
    for k in ('vortex','streak'):
        xs,E,um=o[k];j=np.argmin(abs(xs-x));vals.append(0.5*np.log(E[j]/E[0]))
    print("%5.1f %9.5f %10.5f %10.3f %10.3f | %6.2f %6.2f"%(x,g[i].real,d[i].real,Nl[i],Np[i],vals[0],vals[1]))
i7=np.argmin(abs(xis-7));i22=np.argmin(abs(xis-22))
print("gain xi 7->22: local %.3f  projected %.3f  marched vortex %.3f streak %.3f"%(Nl[i22]-Nl[i7],Np[i22]-Np[i7],
  *[0.5*np.log(o[k][1][np.argmin(abs(o[k][0]-22))]/o[k][1][np.argmin(abs(o[k][0]-7))]) for k in ('vortex','streak')]))
pickle.dump(dict(xis=xis,g=g,d=d,S=S),open('curv/c2_proj.pkl','wb'))
