import sys,pickle,time,numpy as np
from ts3d import *
M7=[(1,1),(1,3),(3,1),(3,3),(2,0),(2,2),(0,2)]
def truth(Re,a0,T,out=10,dt=0.05,Nx=12):
    ts=TS(Re,M7,64,Nx,dt);U,V,E,c=ts.init(a0);prev=None;rec=[];t0=time.time()
    for s_ in range(int(T/dt)):
        U,prev=ts.step(U,V,E,prev)
        if s_%int(out/dt)==0:
            rec.append(((s_+1)*dt,U.copy(),{k:v.copy() for k,v in V.items()},{k:v.copy() for k,v in E.items()}))
            if abs(U-(1-ts.sol.y**2)).max()>0.6 or not np.isfinite(U).all(): break
    return rec
if __name__=="__main__":
    Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);rec=truth(Re,a0,T)
    pickle.dump(rec,open('tr3d_%d_%g.pkl'%(Re,a0),'wb'));print("saved",len(rec))
    ys=64//2 if False else None
