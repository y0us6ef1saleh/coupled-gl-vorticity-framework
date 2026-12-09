import sys,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse
Re0=729.;F=1e-4;g0=0.2077-1.8e-5j

g0=0.2077-1.8e-5j
def Nfac(L,dx,xe):
    a_,q_=L.init_local(g0);X,AL,Q,IT=L.march(xe,dx,q_,a_,keep=False);ai=-AL.imag
    return X,AL,np.concatenate([[0],np.cumsum(0.5*(ai[1:]+ai[:-1])*np.diff(X))])
for w in('uvw','u','energy_v'):
    L=pse.LPSE(Re0,F=F,N=80,weight=w);X,AL,N=Nfac(L,4.0,L.x0+300);print('C1 weight',w,'N(end)=%.6f'%N[-1],'alpha_i(end)=%.6e'%AL[-1].imag)
# CHECK 2: dx
for dx in(1,2,4,8,16):
    L=pse.LPSE(Re0,F=F,N=80);X,AL,N=Nfac(L,float(dx),L.x0+320);d=np.diff(AL.imag);print('C2 dx',dx,'N(end)=%.6f'%N[-1],'sawtooth(max|d2 alpha_i|)=%.2e'%abs(np.diff(d)).max() if len(d)>1 else '')
# keep_px
for dx in(8,4,2,1):
    L=pse.LPSE(Re0,F=F,N=80,keep_px=True)
    try:
        X,AL,N=Nfac(L,float(dx),L.x0+80);print('C2 keep_px dx',dx,'N=%.4f'%N[-1],'alpha_i range %.2e..%.2e'%(AL.imag.min(),AL.imag.max()))
    except Exception as e: print('keep_px dx',dx,'fail',e)
