import numpy as np,time
from p3d import *
al=1.02056
As=[0.0003,0.0005,0.0008,0.001,0.0013,0.0016]
cases={"full":([(1,0),(2,0),(3,0)],False),"mean":([(1,0)],False),"harm":([(1,0),(2,0),(3,0)],True)}
R={}
for N in (32,48):
  for nm,(mo,fr) in cases.items():
    o=curve(al,0.0,mo,fr,As,N=N);a=np.array([x[0] for x in o]);d=np.array([x[1] for x in o])
    X=np.vstack([np.ones_like(a),a**2,a**4]).T;c=np.linalg.lstsq(X,d,rcond=None)[0];R[(N,nm)]=c
    print(N,nm,"d0=%.3f R2=%.4e R4=%.3e"%tuple(c),flush=True)
for N in (32,48):
    f=R[(N,'full')][1]; print(N,"mean/full",R[(N,'mean')][1]/f,"harm/full",R[(N,'harm')][1]/f,"R4/R2^2",R[(N,'full')][2]/f**2)
