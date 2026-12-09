import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import spatial, profiles as P, Grid
from scipy.optimize import brentq,minimize_scalar
g=Grid(64,0,40,stretch=10);prof=P.blasius(ymax=40)
def ai(Re,om,guess=None):
    return spatial.spatial_mode(g,prof,Re,om,0.0,guess if guess is not None else om/0.4+0j)
print('--- critical Reynolds number (spatial, parallel, Blasius): min over omega of the lower-branch neutral Re')
def aim(Re,om): return ai(Re,om,om/0.38+0j).imag
best=(1e9,0)
def Rn(om):
    f=lambda R:aim(R,om); 
    try: return brentq(f,300,900,xtol=1e-4)
    except Exception: return 1e9
r=minimize_scalar(Rn,bounds=(0.09,0.13),method='bounded',options=dict(xatol=1e-5))
om=r.x;Rc=r.fun;a=ai(Rc,om);print('Re_crit(delta*) = %.3f at omega = %.5f alpha = %.5f'%(Rc,om,a.real))
# neutral curve upper/lower branches at Re_delta* = 1000 and 1500 (omega where alpha_i=0)
for Re in (1000,1500):
    f=lambda w:aim(Re,w)
    ws=np.linspace(0.02,0.14,25);v=[f(w) for w in ws];roots=[brentq(f,ws[i],ws[i+1],xtol=1e-7) for i in range(24) if v[i]*v[i+1]<0]
    print('Re %d neutral omega:'%Re,['%.5f'%r_ for r_ in roots])
# max spatial amplification rate at Re 1000 over omega
res=minimize_scalar(lambda w:aim(1000,w),bounds=(0.04,0.09),method='bounded',options=dict(xatol=1e-6));print('Re 1000: max -alpha_i = %.5f at omega %.5f'%(-res.fun,res.x))
