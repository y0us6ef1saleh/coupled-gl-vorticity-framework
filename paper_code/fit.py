import numpy as np, pickle
from pnl import *
def fit(M,fr,As):
    o=curve(M,fr,As); a=np.array([x[0] for x in o]); d=np.array([x[1] for x in o])
    X=np.vstack([a**2,a**4,a**6]).T; c=np.linalg.lstsq(X,d,rcond=None)[0]; return c
As=[0.0003,0.0005,0.0008,0.001,0.0013,0.0016,0.002]
out={}
for name,(M,fr) in {"full":(4,False),"meanflow_only":(1,False),"harmonic_only":(4,True)}.items():
    c=fit(M,fr,As); out[name]=c; print(name,"R2=%.4e R4=%.4e R6=%.3e"%tuple(c),flush=True)
R2,R4=out["full"][:2]
print("fold prediction Re_min=",5772.22-R2**2/(4*R4),"a_fold=",np.sqrt(-R2/(2*R4)))
# full curve scan
sol=Sol(4,False);z=init(sol,0.001);best=(1e9,0)
for a in np.arange(0.001,0.05,0.001):
    z,nr=newton(sol,z,a,it=60,tol=1e-10)
    Re=sol.unpack(z)[2]
    if Re<best[0]: best=(Re,a)
print("numerical fold Re_min=",best)
pickle.dump(out,open('fit.pkl','wb'))
