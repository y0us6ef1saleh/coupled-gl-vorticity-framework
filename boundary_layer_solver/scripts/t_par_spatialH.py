"""Spatial NPSE in PARALLEL Blasius flow at fixed Re (same profile/Re/omega as the temporal Galerkin run): effective growth vs amplitude."""
import sys,pickle;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
Re=float(sys.argv[1]);F=float(sys.argv[2]);A0=float(sys.argv[3]);L=float(sys.argv[4]);om=F*Re
prof=P.blasius(ymax=40);gg=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(gg,prof,Re,om,0.0,om/0.4+0j)
N=npse.NPSE(Re,omega=om,N=100,H=int(sys.argv[5]),mode='parallel',stretch=10.0,modes=[(h,0) for h in range(int(sys.argv[5])+1)]);a,st=N.init_fund(al,A0)
out=N.march(N.x0+L,4.0,st,a,relax=0.5,maxouter=150);amp=N.amplitudes(out);x=np.array(out['x']);ai=np.array(out['alpha']).imag
ub=np.array([s[(0,0)][:N.nb].real for s in out['st']]);A1=amp[(1,0)]
print('Re %g omega %.5f linear alpha_i %.6f ; nonconv %d'%(Re,om,al.imag,(~out['conv']).sum()))
print('x     A1(u-max)  alpha_i(NPSE)  alpha_i - alpha_i,lin  | ubar max | ubar/A1^2')
for i in range(0,len(x),max(1,len(x)//14)): print('%6.0f %.3e %+.5e %+.3e | %.2e | %.3f'%(x[i]-N.x0,A1[i],ai[i],ai[i]-al.imag,abs(ub[i]).max(),abs(ub[i]).max()/A1[i]**2))
pickle.dump(dict(x=x,ai=ai,A1=A1,A2=amp[(2,0)],A3=amp[(3,0)],ub=ub,al=al),open('par_spatial_%g_H%s.pkl'%(Re,sys.argv[5]),'wb'))
