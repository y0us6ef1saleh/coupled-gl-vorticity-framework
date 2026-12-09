"""Independent integral check of the mean-flow (0,0) mode: momentum-integral balance
d/dx[ int u_m(1-u_m) dy - int <u'^2> dy ] = (1/Re0) du_m/dy|_wall,  u_m = U + ubar  (dp/dx=0, <u'v'>=0 at wall/infinity, pressure-mean dropped)."""
import sys,pickle;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
F=1e-4;R0=758.;Rend=float(sys.argv[2]);A0=float(sys.argv[1]);dx=float(sys.argv[3]);relax=float(sys.argv[4])
prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(g,prof,R0,F*R0,0.0)
N=npse.NPSE(R0,F=F,N=100,H=3,stretch=10.0,modes=[(h,0) for h in range(4)]);a,st=N.init_fund(al,A0)
out=N.march(N.x0*(Rend/R0)**2,dx,st,a,relax=relax,maxouter=120)
w=N._wts();D=N.grid.D;n=N.nb;Re0=N.Re0
def terms(x,s,Phi):
    b=N.base(x);U=b['U'];ub=s[(0,0)][:n].real;um=U+ub
    fl=sum(2*abs(s[(h,0)][:n])**2*np.exp(-2*h*Phi) for h in range(1,N.H+1))
    Th=w@(um*(1-um))-w@fl; Th0=w@(U*(1-U))
    tau=(D@um)[0]/Re0; return Th,Th0,tau,(D@U)[0]/Re0,w@(ub)
X=out['x'];T=[terms(x,s,P_) for x,s,P_ in zip(X,out['st'],out['Phi'])];T=np.array(T)
dTh=np.gradient(T[:,0],X);dTh0=np.gradient(T[:,1],X)
Re=R0*np.sqrt(X/N.x0)
res=dTh-T[:,2];res0=dTh0-T[:,3]
print('A0=%g dx=%g  conv-fail %d'%(A0,dx,(~out['conv']).sum()))
print('Re   dTheta/dx   wall-shear   resid   resid_base(A=0 part)  | mean-flow effect on tau: (tau-tau0)/tau0')
for r in (800,900,1000,1100,1200,1300):
    i=np.argmin(abs(Re-r)); print('%5.0f %.5e %.5e %.2e %.2e | %.3f'%(Re[i],dTh[i],T[i,2],res[i],res0[i],(T[i,2]-T[i,3])/T[i,3]))
sel=(Re>780)&(Re<Rend-20)
print('max |resid| %.3e ; max |resid_base| %.3e ; max |tau-tau0| %.3e ; max|dTh-dTh0| %.3e'%(abs(res[sel]).max(),abs(res0[sel]).max(),abs(T[sel,2]-T[sel,3]).max(),abs(dTh-dTh0)[sel].max()))
