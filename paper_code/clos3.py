import os;os.environ['MM']='3';os.environ['NXX']='16'
import numpy as np,pickle,warnings,glob;warnings.filterwarnings("ignore")
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import td5;from td5 import *
from frozen import Ub,WCC
tst=[(5650.,.004),(5650.,.008),(5500.,.006),(5850.,.004)]
RAW={}
for f in sorted(glob.glob('truth5_M8_*.pkl')):
    k=tuple(float(x) for x in f.split('M8_')[1][:-4].split('_'));RAW[k]=pickle.load(open(f,'rb'))
AUG=os.environ.get('AUG','1')=='1'
if AUG:
    for i,(k,rec) in enumerate(pickle.load(open('aug.pkl','rb'))):
        RAW[(k[0],k[1],i)]=[(t,None,U,None,EN(P[1]),P) for t,U,P in rec if np.isfinite(EN(P[1]))]
trn=[k for k in RAW if k not in tst]
def tilde(P):
    th=np.angle(P[1,i0]);return np.array([P[n]*np.exp(-1j*n*th) for n in range(P.shape[0])]),th
def cat(z): return np.r_[z.real,z.imag]
def uncat(v): n=len(v)//2;return v[:n]+1j*v[n:]
def data(keys):
    X=[];Y=[];meta=[]
    for k in keys:
        for r in RAW[k]:
            T,th=tilde(r[5]);dU=np.real(r[2])-Ub
            X.append((cat(T[2]),dU,EN(r[5][1]),k[0]));Y.append(cat(T[3]));meta.append(k)
    return X,np.array(Y)
Xa,Ya=data(trn);Xb,Yb=data(tst)
# POD of mean distortion, PCA of psi2~ and psi3~
sw=np.sqrt(WCC)[None,:];dUa=np.array([x[1] for x in Xa]);_,_,Vt=np.linalg.svd(dUa*sw,full_matrices=False);Phi=np.real((Vt[:6]/sw).T)
coef=lambda dU:np.real((Phi.T*WCC)@dU)
Y2=np.array([x[0] for x in Xa]);_,_,V2=np.linalg.svd(Y2,full_matrices=False);V2=V2[:8]
_,_,V3=np.linalg.svd(Ya,full_matrices=False);V3=V3[:8]
def feat(p2cat,dU,A,Re):
    n2=np.linalg.norm(p2cat)+1e-14;p2cat=p2cat/n2
    return np.r_[V2@p2cat*3,coef(dU)*50,np.log(A),np.log(n2/A**2+1e-9)/5,(Re-5600)/300]
def _old(p2cat,dU,A,Re): return np.r_[V2@p2cat/np.abs(V2@Y2.T).max(1)[:0].sum() if False else V2@p2cat*10,coef(dU)*50,np.log(A),(Re-5600)/300]
def F(X): return np.array([feat(*x) for x in X])
Fa=F(Xa);Fb=F(Xb);sc=StandardScaler().fit(Fa);scl=np.array([A_*np.linalg.norm(x[0]) for x,A_ in zip(Xa,[x[2] for x in Xa])])+1e-14;Yn=Ya/scl[:,None];_,_,V3=np.linalg.svd(Yn,full_matrices=False);V3=V3[:8];Za=Yn@V3.T;zs=Za.std(0)
m3=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-4,max_iter=3000,random_state=0).fit(sc.transform(Fa),Za/zs)
FMIN=sc.transform(Fa).min(0);FMAX=sc.transform(Fa).max(0)
def psi3(x):  # x=(p2cat,dU,A,Re)
    return uncat((m3.predict(np.clip(sc.transform(feat(*x)[None]),FMIN,FMAX))[0]*zs)@V3)*x[2]*(np.linalg.norm(x[0]))
if __name__=="__main__":
    sb=np.array([x[2]*np.linalg.norm(x[0]) for x in Xb]);P=(m3.predict(sc.transform(Fb))*zs@V3)*sb[:,None]
    print("psi3~ held-out rel err (learned) %.3f ; PCA-8 recon floor %.4f"%(np.linalg.norm(P-Yb)/np.linalg.norm(Yb),np.linalg.norm(Yb@V3.T@V3-Yb)/np.linalg.norm(Yb)))
    print("psi3 amplitude vs psi2 ratio:",np.linalg.norm(Yb)/np.linalg.norm(np.array([x[0] for x in Xb])))
