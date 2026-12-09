import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
N=int(sys.argv[1]);dt=float(sys.argv[2]);T=float(sys.argv[3]);tag=sys.argv[4]
modes=[(n,m) for n in range(3) for m in range(9) if (n+m)%2==0 and (n,m)!=(0,0)]
ts=TS(9500.,modes,N,8,dt);U,V,E,c=ts.init(2e-4);prev=None;rec=[]
ev=int(round(20/dt))
for s_ in range(int(round(T/dt))):
    U,prev=ts.step(U,V,E,prev)
    if (s_+1)%ev==0: rec.append(((s_+1)*dt,abs(V[(1,1)][ts.ys]),abs(V[(0,2)][ts.ys]),np.sqrt(ts.w@(U-(1-ts.sol.y**2))**2)))
pickle.dump(rec,open('sens_%s.pkl'%tag,'wb'));print('done',tag)
