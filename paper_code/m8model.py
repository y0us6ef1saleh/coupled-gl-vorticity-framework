import numpy as np,pickle,warnings;warnings.filterwarnings("ignore")
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from frozen import *   # Ub,WCC,D,D2,N,y, mean_solver
L=pickle.load(open('lab8.pkl','rb'))
tst=[(5650.,.004),(5650.,.008),(5500.,.006),(5850.,.004)]
trn=[k for k in L if k not in tst]
dUa=np.array([r[2]-Ub for k in trn for r in L[k]]);sw=np.sqrt(WCC)[None,:]
_,S_,Vt=np.linalg.svd(dUa*sw,full_matrices=False);RP=6
Phi=np.real((Vt[:RP]/sw).T);coef=lambda dU:np.real((Phi.T*WCC)@np.real(dU));recon=lambda c:Phi@c
Sall=np.array([np.real(r[5]) for k in trn for r in L[k]]);_,Ss,Vs=np.linalg.svd(Sall-0,full_matrices=False);RS=10;PS=np.real(Vs[:RS])  # PCA of total stress
print("stress PCA energy r=%d: %.6f"%(RS,np.sum(Ss[:RS]**2)/np.sum(Ss**2)))
def feat(dU,A,Re): return np.r_[coef(dU)*50,np.log(A),(Re-5600)/300]
def XY(keys,skip=1):
    X=[];Ys=[];Yd=[]
    for k in keys:
        for r in L[k][::skip]:
            if not np.isfinite(r[4]): continue
            X.append(feat(r[2]-Ub,r[1],k[0]));Ys.append(PS@np.real(r[5]));Yd.append(r[4])
    return np.array(X),np.array(Ys),np.array(Yd)
Xt,Yst,Ydt=XY(trn);Xh,Ysh,Ydh=XY(tst)
sc=StandardScaler().fit(Xt);ssd=Yst.std(0);ds=Ydt.std()
mS=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-4,max_iter=3000,random_state=0).fit(sc.transform(Xt),Yst/ssd)
mD=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-4,max_iter=3000,random_state=0).fit(sc.transform(Xt),Ydt/ds)
def stress(x): return (mS.predict(sc.transform(x[None]))[0]*ssd)@PS
def dlog(x): return mD.predict(sc.transform(x[None]))[0]*ds
if __name__=="__main__":
    ps=mS.predict(sc.transform(Xh))*ssd;print("held-out total-stress rel err %.3f"%(np.linalg.norm(ps-Ysh)/np.linalg.norm(Ysh)))
    pd=mD.predict(sc.transform(Xh))*ds;print("held-out dlogA/dt rms err %.2e (signal %.2e)"%(np.sqrt(np.mean((pd-Ydh)**2)),Ydh.std()))
