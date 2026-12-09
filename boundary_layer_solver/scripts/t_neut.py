import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
Re=float(sys.argv[1]);which=sys.argv[2];A0=float(sys.argv[3]);L=float(sys.argv[4]);om=86e-6*Re
prof=P.blasius(ymax=40);gg=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(gg,prof,Re,om,0.0,om/0.35+0j)
mm={'harm':[(h,0) for h in range(1,4)],'mean':[(0,0),(1,0)],'both':[(h,0) for h in range(4)]}[which]
N=npse.NPSE(Re,omega=om,N=100,H=(1 if which=='mean' else 3),mode='parallel',stretch=10.0,modes=mm);a,st=N.init_fund(al,A0)
out=N.march(N.x0+L,4.0,st,a,relax=0.5,maxouter=150);amp=N.amplitudes(out);ai=np.array(out['alpha']).imag;A1=np.array(amp[(1,0)]);x=np.array(out['x'])-N.x0
print('Re %g %s linear alpha_i %.3e nonconv %d'%(Re,which,al.imag,(~out['conv']).sum()))
for i in range(0,len(x),max(1,len(x)//10)): print('  x=%5.0f A1=%.4e  d alpha_i = %+.4e  /A1^2 = %+.3f'%(x[i],A1[i],ai[i]-al.imag,(ai[i]-al.imag)/A1[i]**2))
