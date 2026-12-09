import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
M12=[(0,6),(1,5),(2,6),(0,2),(0,4),(1,1),(1,3),(2,0),(2,2),(2,4),(3,1),(3,3),(4,0),(4,2),(4,4)]
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);dt=0.05
ts=TS(Re,M12,64,20,dt);U,V,E,c=ts.init(a0);prev=None;rec=[];t0=time.time()
for s_ in range(int(T/dt)):
    U,prev=ts.step(U,V,E,prev)
    if s_%int(10/dt)==0:
        rec.append(((s_+1)*dt,U.copy(),{k:v.copy() for k,v in V.items()},{k:v.copy() for k,v in E.items()}))
        if abs(U-(1-ts.sol.y**2)).max()>0.6 or not np.isfinite(U).all(): break
pickle.dump(rec,open('tr3dhi2_%d_%g.pkl'%(Re,a0),'wb'));print("saved",len(rec),"%.0fs"%(time.time()-t0))
