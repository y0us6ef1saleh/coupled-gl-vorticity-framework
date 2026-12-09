import numpy as np,pickle
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from frozen import *
# ---- Step 3: POD of mean-flow distortion (training runs only)
dUall=np.array([r[2]-Ub for k in train for r in TR[k]])
sw=np.sqrt(WCC)[None,:]
Uu,S,Vt=np.linalg.svd(dUall*sw,full_matrices=False)
en=np.cumsum(S**2)/np.sum(S**2)
RPOD=6
Phi=np.real((Vt[:RPOD]/sw).T)          # columns = modes in physical variables (weighted-orthonormal)
def coef(dU): return np.real((Phi.T*WCC)@dU)
def recon(c): return Phi@c
if __name__=="__main__":
    print("POD energy captured by r=1..8:",np.round(en[:8],5))
    err=[]
    for k in test:
        dU=np.array([r[2]-Ub for r in TR[k]]);rec=np.array([recon(coef(d)) for d in dU])
        err.append(np.sqrt(np.sum(WCC*(rec-dU)**2)/np.sum(WCC*dU**2)))
    print("held-out reconstruction rel error with r=%d:"%RPOD,np.round(err,4),"| wall values of modes:",np.abs(Phi[[0,-1],:]).max())
