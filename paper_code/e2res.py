import numpy as np,pickle
from roll2 import *
labd={(k_,i):(s,R) for k_,i,s,R in lab}
def resid(key):
    Re=key[0];tr=TR[key];Rr=F[key];Us=np.array([r[2] for r in tr]);ts=np.array([r[0] for r in tr])
    dUdt=np.gradient(Us,ts,axis=0);out=[]
    for k in range(0,len(tr),2):
        R=labd[(key,k)][1];A=Rr[k,1]
        T0=(D2@Us[k])/Re-D@(A**2*R);G=-(WCC@T0)/2;pred=T0+G
        r=dUdt[k]-pred;r[[0,N]]=0
        out.append((np.r_[coef(Us[k]-Ub)*50,(Re-5600)/300,np.log(A)],r,dUdt[k]))
    return out
if __name__=="__main__":
    for key in test:
        o=resid(key);rel=[np.linalg.norm(a[1])/max(np.linalg.norm(a[2]),1e-12) for a in o if np.exp(a[0][-1])>0.006]
        print(key,"E2 resid with exact-label R / true tend: median %.2f"%np.median(rel))
