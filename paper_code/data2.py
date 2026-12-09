import numpy as np,pickle
from hyb2 import *
BS={}
def tend_resid(key):
    Re=key[0];BS.setdefault(Re,basis(Re));Rb=BS[Re]['Rb'];tr=TR[key];Rr=F[key]
    Us=np.array([r[2] for r in tr]);ts=np.array([r[0] for r in tr]);AE=Rr[:,1]
    dUdt=np.gradient(Us,ts,axis=0);rows=[]
    for k in range(len(tr)):
        T0=(D2@Us[k])/Re-D@(AE[k]**2*Rb);G=-(WCC@T0)/2;pred=T0+G
        rU=dUdt[k]-pred;rU[[0,N]]=0
        rows.append((rU,dUdt[k],pred))
    return rows
if __name__=="__main__":
    for key in test+train[:4]:
        rows=tend_resid(key);Rr=F[key];m=Rr[:,1]>0.006
        rel=[np.linalg.norm(r[0])/max(np.linalg.norm(r[1]),1e-12) for r,mm in zip(rows,m) if mm]
        print(key,"frozen-E2 tendency residual / true tendency (median over states): %.2f  (10-90%%: %.2f-%.2f)"%(np.median(rel),np.percentile(rel,10),np.percentile(rel,90)))
