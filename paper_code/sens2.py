import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
N=int(sys.argv[1]);T=float(sys.argv[2]);tag=sys.argv[3];dt=0.05
modes=[(n,m) for n in range(3) for m in range(9) if (n+m)%2==0 and (n,m)!=(0,0)]
# target L2 amplitude fixed from the N=64 initial condition
t64=TS(9500.,modes,64,8,dt);U,V,E,c=t64.init(2e-4);target=np.sqrt(t64.w@abs(V[(1,1)])**2)
ts=TS(9500.,modes,N,8,dt);U,V,E,c=ts.init(2e-4)
sc=target/np.sqrt(ts.w@abs(V[(1,1)])**2);V[(1,1)]=V[(1,1)]*sc
prev=None;rec=[];ev=int(round(20/dt))
for s_ in range(int(round(T/dt))):
    U,prev=ts.step(U,V,E,prev)
    if (s_+1)%ev==0: rec.append(((s_+1)*dt,np.sqrt(ts.w@abs(V[(1,1)])**2),np.sqrt(ts.w@abs(V[(0,2)])**2),np.sqrt(ts.w@(U-(1-ts.sol.y**2))**2)))
pickle.dump(rec,open('sens2_%s.pkl'%tag,'wb'));print('done',tag)
