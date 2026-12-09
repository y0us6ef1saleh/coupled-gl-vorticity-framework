import numpy as np
from e2res import *
Xr=[];Yr=[]
for k in train:
    for x,r,d in resid(k): Xr.append(x);Yr.append(coef(r))
Xr=np.array(Xr);Yr=np.array(Yr);s3=StandardScaler().fit(Xr);ys=Yr.std(0)
mres=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-4,max_iter=2000,random_state=0).fit(s3.transform(Xr),Yr/ys)
def run3(key,dt=1.0,T=3400,useres=True):
    Re,a0=key;A=TR[key][0][4];U=Ub.copy();t=0;rec=[];nxt=0;Mi,Ubv=mean_solver(Re,dt)
    for s in range(int(T/dt)):
        dU=U-Ub;x=mk(Re,dU);sig=msig.predict(x)[0]/1e3;Rb=mR.predict(x)[0]*Rs
        src=-(D@(A**2*Rb))
        if useres:
            xx=np.r_[coef(dU)*50,(Re-5600)/300,np.log(A)][None];src=src+recon(mres.predict(s3.transform(xx))[0]*ys)
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U+dt*src))
        G=(4/3-WCC@Ua)/(dt*(WCC@Ubv));U=Ua+G*dt*Ubv
        A=A*np.exp(dt*sig);t+=dt
        if not np.isfinite(A) or A>2: return rec,t
        if t>=nxt: rec.append((t,A,U.copy(),sig));nxt+=5.0
    return rec,None
if __name__=="__main__":
    for k in test+train[:2]:
        rec,f=run3(k);print(k,"fail",f,metrics(k,rec) if rec else None)
