"""S1b (a posteriori): evolve the full m<=16 reference, but the force on the x-averaged (n=0) modes and mean flow is computed
from the wave truncated to n=1, m<=MK (all other modes evolve with their exact force). Compare with the untruncated reference run."""
import sys,os,pickle,numpy as np,time,warnings;warnings.filterwarnings("ignore")
sys.path.insert(0,os.environ['CODE']);from ts3d import *
from cmp3d import y,ys,w
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);MK=int(sys.argv[4]);tag=sys.argv[5];mmax=int(sys.argv[6])
modes=[(n,m) for n in range(0,3) for m in range(0,mmax+1) if (n+m)%2==0 and (n,m)!=(0,0)]
ts=TS(Re,modes,64,8,0.05)
nl0=ts.nl
def trunc_nl(U,V,E):
    out,h0=nl0(U,V,E)
    if MK<=0: return out,h0
    V1={k:(0*v if (k[0]==1 and k[1]>MK) else v) for k,v in V.items()};E1={k:(0*v if (k[0]==1 and k[1]>MK) else v) for k,v in E.items()}
    o1,h01=nl0(U,V1,E1)
    for k in out:
        if k[0]==0: out[k]=o1[k]
    return out,h01
ts.nl=trunc_nl
U,V,E,c=ts.init(a0);prev=None;rec=[];t0=time.time()
for s_ in range(int(T/ts.dt)+1):
    if s_%int(10/ts.dt)==0 and s_>0: rec.append((s_*ts.dt,U.copy(),{k:v.copy() for k,v in V.items()},{k:v.copy() for k,v in E.items()}))
    U,prev=ts.step(U,V,E,prev)
pickle.dump(rec,open('s1b_%s.pkl'%tag,'wb'));print('done',tag,time.time()-t0)
