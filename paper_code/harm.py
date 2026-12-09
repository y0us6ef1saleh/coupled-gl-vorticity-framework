import numpy as np,pickle,sys
from td2 import *
def analyze(key):
    Re=key[0];tr=pickle.load(open('truth3_h_%d_%g.pkl'%key,'rb'));ts=np.array([r[0] for r in tr])
    Us=np.array([r[2] for r in tr]);dUdt=np.gradient(Us,ts,axis=0);out=[]
    for k in range(len(tr)):
        P=tr[k][5];Mm=P.shape[0]-1
        S=[2*n*AL*np.real(1j*(D@P[n])*np.conj(P[n])) for n in range(1,Mm+1)]
        a=D2@Us[k]/Re;res=[]
        for use in (1,2,Mm):
            St=sum(S[:use]);T0=a-D@St;G=-(WCC@T0)/2 if False else None
            # flux-constrained constant forcing: fit constant offset
            r=dUdt[k]-T0;r=r-np.mean(r[2:-2]);res.append(np.linalg.norm(r[2:-2]))
        out.append((tr[k][4],np.linalg.norm(dUdt[k][2:-2]-np.mean(dUdt[k][2:-2])),res,[np.linalg.norm(s) for s in S[:3]]))
    return out
if __name__=="__main__":
    from frozen import WCC
    for key in [tuple(map(float,a.split(','))) for a in sys.argv[1:]]:
        o=analyze(key)
        for i in range(0,len(o),max(1,len(o)//8)):
            A,dn,res,sn=o[i];print(key,"A=%.3f |dU/dt|=%.2e resid n=1:%.2e n<=2:%.2e all:%.2e | stress norms %s"%(A,dn,res[0],res[1],res[2],np.round(sn,5)))
