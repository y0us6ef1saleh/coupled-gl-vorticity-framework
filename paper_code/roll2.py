import numpy as np,pickle,sys
from sur import *
sR=StandardScaler().fit(Xt)
msig=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-4,max_iter=3000,random_state=0).fit(sR.transform(Xt),Yt*1e3)
Rs=Rt.std()
mR=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-4,max_iter=3000,random_state=0).fit(sR.transform(Xt),Rt/Rs)
pR=mR.predict(sR.transform(Xh))*Rs
print("R-shape held-out rel err (learned) %.3f vs frozen Rb"%(np.linalg.norm(pR-Rh)/np.linalg.norm(Rh)))
def mk(Re,x): return sR.transform(np.r_[coef(x)*50,(Re-5600)/300][None])
def run(key,dt=1.0,T=3400):
    Re,a0=key;A=TR[key][0][4];U=Ub.copy();t=0;rec=[];nxt=0;Mi,Ubv=mean_solver(Re,dt)
    for s in range(int(T/dt)):
        dU=U-Ub;x=mk(Re,dU);sig=msig.predict(x)[0]/1e3;Rb=mR.predict(x)[0]*Rs
        src=-(D@(A**2*Rb))
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U+dt*src))
        G=(4/3-WCC@Ua)/(dt*(WCC@Ubv));U=Ua+G*dt*Ubv
        A=A*np.exp(dt*sig);t+=dt
        if not np.isfinite(A) or A>2: return rec,t
        if t>=nxt: rec.append((t,A,U.copy(),sig));nxt+=5.0
    return rec,None
if __name__=="__main__":
    for k in test+train[:2]:
        rec,f=run(k);print(k,"fail",f,end=" ")
        try: print(metrics(k,rec))
        except Exception as e: print("metrics err",e)
