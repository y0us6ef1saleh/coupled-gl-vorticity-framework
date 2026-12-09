import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse
Re0=729.;F=1e-4;g0=0.2077-1.8e-5j
def run(w,dx=2.0,xe=None,**kw):
    L=pse.LPSE(Re0,F=F,N=80,weight=w,**kw);a,q=L.init_local(g0);xe=xe or L.x0+320
    X,AL,Q,IT=L.march(xe,dx,q,a);ai=-AL.imag
    Nint=np.concatenate([[0],np.cumsum(0.5*(ai[1:]+ai[:-1])*np.diff(X))])
    um=np.array([L.umax(qq) for qq in Q]); wt=L.grid.w
    # perturbation kinetic energy per unit span (velocity components)
    E=np.array([np.sum(wt*np.sum(abs(qq[:3*L.nb].reshape(3,-1))**2,axis=0)) for qq in Q])
    Gu=np.log(um/um[0])+Nint; GE=0.5*np.log(E/E[0])+Nint
    return X,Nint,Gu,GE
R={w:run(w) for w in('uvw','u','energy_v')}
for w,(X,N,Gu,GE) in R.items(): print(w,'int(-alpha_i)=%.5f  growth of max|u| = %.5f  growth of energy-norm = %.5f'%(N[-1],Gu[-1],GE[-1]))
ref=R['uvw'];
for w in('u','energy_v'):
    print(w,'vs uvw: max|dGu| over x = %.2e, max|dGE| = %.2e, final dGu %.2e'%(abs(R[w][2]-ref[2]).max(),abs(R[w][3]-ref[3]).max(),R[w][2][-1]-ref[2][-1]))
# sign alternation of second difference of alpha_i at dx=1 (sawtooth) -- number of sign changes
for dx in(1.,2.,4.,8.):
    L=pse.LPSE(Re0,F=F,N=80);a,q=L.init_local(g0);X,AL,Q,IT=L.march(L.x0+320,dx,q,a,keep=False);d2=np.diff(AL.imag,2);s=np.sign(d2);print('dx',dx,'sign changes of d2(alpha_i): %d of %d'%((s[1:]!=s[:-1]).sum(),len(s)-1))
