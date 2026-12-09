"""non-parallel NPSE at Re0=800, omega=86e-6*800 (DNS comparison). args: A0 H L dx tag"""
import sys,pickle,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
F=86e-6;R0=800.;A0=float(sys.argv[1]);H=int(sys.argv[2]);L=float(sys.argv[3]);dx=float(sys.argv[4]);tag=sys.argv[5]
prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(g,prof,R0,F*R0,0.0)
N=npse.NPSE(R0,F=F,N=100,H=H,stretch=10.0,modes=[(h,0) for h in range(H+1)]);a,st=N.init_fund(al,A0)
t=time.time();out=N.march(N.x0+L,dx,st,a,relax=0.5,maxouter=150);amp=N.amplitudes(out);x=np.array(out['x'])-N.x0
ub=np.array([s[(0,0)][:N.nb].real for s in out['st']])
print('lin alpha0',al,'nonconv',(~out['conv']).sum(),'time %.0fs'%(time.time()-t))
for xx in (100,200,300,400,500,600,700,800):
    i=np.argmin(abs(x-xx));
    if xx<=x.max(): print(xx,'A1 %.3e A2 %.3e ub %.3e alpha_i %.5f'%(amp[(1,0)][i],amp.get((2,0),[0]*len(x))[i],abs(ub[i]).max(),np.array(out['alpha'])[i].imag))
pickle.dump(dict(x=x,A={k:v for k,v in amp.items()},alpha=np.array(out['alpha']),ub=ub,om=F*R0),open('npnp_%s.pkl'%tag,'wb'))
