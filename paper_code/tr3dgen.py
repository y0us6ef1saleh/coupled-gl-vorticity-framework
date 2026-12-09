import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);dt=float(sys.argv[4]);nmax=int(sys.argv[5]);mmax=int(sys.argv[6]);Nx=int(sys.argv[7]);tag=sys.argv[8]
modes=[(n,m) for n in range(nmax+1) for m in range(mmax+1) if (n+m)%2==0 and (n,m)!=(0,0)]
ts=TS(Re,modes,64,Nx,dt);U,V,E,c=ts.init(a0);prev=None;rec=[];t0=time.time();every=int(round(10/dt))
for s_ in range(int(T/dt)):
    U,prev=ts.step(U,V,E,prev)
    if (s_+1)%every==0:
        rec.append(((s_+1)*dt,U.copy(),{k:v.copy() for k,v in V.items()},{k:v.copy() for k,v in E.items()}))
        if abs(U-(1-ts.sol.y**2)).max()>0.6 or not np.isfinite(U).all(): break
pickle.dump(rec,open('g3_%s.pkl'%tag,'wb'));print("saved",tag,len(rec),len(modes),"modes %.0fs"%(time.time()-t0))
