import sys,pickle,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
F=1e-4;R0=758.;Rend=1300.
prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10)
al=spatial.spatial_mode(g,prof,R0,F*R0,0.0)
res={}
for A0 in (1e-9,2e-3,5e-3,1e-2):
    t=time.time();mean=True
    modes=[(h,0) for h in range(0,4)] if mean else [(h,0) for h in range(1,4)]
    N=npse.NPSE(R0,F=F,N=100,H=3,stretch=10.0,modes=modes)
    a,st=N.init_fund(al,A0)
    out=N.march(N.x0*(Rend/R0)**2,4.0,st,a)
    amp=N.amplitudes(out);Re=R0*np.sqrt(out['x']/N.x0)
    res[A0]=dict(Re=Re,alpha=out['alpha'],Phi=out['Phi'],amp={m:v for m,v in amp.items()},its=out['its'])
    k=np.argmax(amp[(1,0)])
    print('A0=%.0e: max A1=%.3e at Re=%.0f | A1(end)=%.3e | A2 max %.2e | mean max %.2e | outer its max %d | %.0fs'%(A0,amp[(1,0)].max(),Re[k],amp[(1,0)][-1],amp[(2,0)].max(),amp[(0,0)].max(),out['its'].max(),time.time()-t),flush=True)
    pickle.dump(res,open('np1.pkl','wb'))
