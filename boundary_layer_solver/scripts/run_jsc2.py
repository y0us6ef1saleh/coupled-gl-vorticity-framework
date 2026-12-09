import sys,pickle,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
R0=688.315;F=86e-6;Rend=1700.;A0=float(sys.argv[1]);relax=float(sys.argv[2]);dx=float(sys.argv[3])
prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(g,prof,R0,F*R0,0.0,0.2+0j)
N=npse.NPSE(R0,F=F,N=100,H=int(sys.argv[4]),stretch=10.0,keep_px=bool(int(sys.argv[5])),modes=[(h,0) for h in range(int(sys.argv[4])+1)]);a,st=N.init_fund(al,A0);t=time.time()
out=N.march(N.x0*(Rend/R0)**2,dx,st,a,relax=relax,maxouter=150);amp=N.amplitudes(out);Re=R0*np.sqrt(out['x']/N.x0)
i=np.nanargmax(amp[(1,0)]);print('H=%s px=%s dx=%g A0=%g alpha0=%s | fundamental max %.4e at Re %.0f | end %.3e | A2 max %.2e | mean max %.2e | nonconv %d | %.0fs'%(sys.argv[4],sys.argv[5],dx,A0,al,amp[(1,0)][i],Re[i],amp[(1,0)][-1],np.nanmax(amp[(2,0)]),np.nanmax(amp[(0,0)]),(~out['conv']).sum(),time.time()-t))
for r in (700,800,900,1000,1200,1413,1519,1650):
    j=np.argmin(abs(Re-r));print('Re %4.0f  A1 %.3e  A2 %.2e  mean %.2e  alpha_i %.5f'%(Re[j],amp[(1,0)][j],amp[(2,0)][j],amp[(0,0)][j],out['alpha'][j].imag))
pickle.dump(dict(Re=Re,alpha=out['alpha'],amp=amp,conv=out['conv']),open('jsc_%g_%s_%s_%s_%s.pkl'%(A0,relax,dx,sys.argv[4],sys.argv[5]),'wb'))
