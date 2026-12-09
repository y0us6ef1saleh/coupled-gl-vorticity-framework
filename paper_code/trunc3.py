import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);tag=sys.argv[4];modes=eval(sys.argv[5]);Nx=int(sys.argv[6])
ts=TS(Re,modes,64,Nx,0.05);U,V,E,c=ts.init(a0);prev=None;rec=[];t0=time.time();every=200
for s_ in range(int(T/0.05)):
    U,prev=ts.step(U,V,E,prev)
    if (s_+1)%every==0:
        rec.append(((s_+1)*0.05,U.copy(),{k:v.copy() for k,v in V.items()},{k:v.copy() for k,v in E.items()}))
        if len(rec)%10==0: pickle.dump(rec,open('tr_%s.pkl'%tag,'wb'));print('t=%.0f %.0fs'%((s_+1)*0.05,time.time()-t0),flush=True)
        if abs(U-(1-ts.sol.y**2)).max()>0.6 or not np.isfinite(U).all(): break
pickle.dump(rec,open('tr_%s.pkl'%tag,'wb'));print("saved",tag,len(rec),"%.0fs"%(time.time()-t0))
