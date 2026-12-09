import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import *
res=pickle.load(open('curv/nl_c.pkl','rb'))
A=np.array([r[2] for r in res if r[0]==4 and r[1]>1e-4]);g=np.array([r[3] for r in res if r[0]==4 and r[1]>1e-4]);g0=[r[3] for r in res if r[0]==4 and r[1]<1e-4][0]
b=(g0-g)/A**2;P=np.polyfit(A**2,b,1);print("beta_eff = beta0 + beta2 A1^2 :  beta0=%.4f  beta2=%.3f  (A1 = max|u1|; fit residual %.1e)"%(P[1],P[0],np.abs(np.polyval(P,A**2)-b).max()))
# vorticity amplitude of the mode: omega_x = dw/dy - dv/dz  for the eigenmode (frozen, G^2=6, lam=0.5)
Re0=100.0;lam=0.5;kap=-6.0/Re0**2;m=March(N=60,ymax=40.0);m.frozen=True;n=m.nb;y=m.y
v=y**2*np.exp(-(y/2.5)**2);q=np.zeros(4*n,complex);q[n:2*n]=v;q[2*n:3*n]=-(m.D@v)/(1j*lam)
for k in range(3):
    for r in (k*n,k*n+m.N): q[r]=0
xs,E,um,ql=march(m,Re0,lam,kap,1.0,13.0,0.02,q0=q,every=50)
u,vv,w=ql[:n],ql[n:2*n],ql[2*n:3*n];wx=m.D@w-1j*lam*vv
print("mode shape: max|omega_x|/max|u| = %.4f  (omega_x = w_y - v_z) -> beta_VS (per |omega_x|max^2) = beta2/ratio^2 = %.3f"%(abs(wx).max()/abs(u).max(),P[0]/(abs(wx).max()/abs(u).max())**2))
print("Landau-predicted saturation A1 =",np.sqrt(( -P[1]+np.sqrt(P[1]**2+4*P[0]*g0))/(2*P[0])),"  (full nonlinear march saturates at 0.19 (nm=2) / 0.21 (nm=3))")
