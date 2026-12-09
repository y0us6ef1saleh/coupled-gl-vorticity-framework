import numpy as np,warnings;warnings.filterwarnings("ignore")
from e2res import *
# per-state effective gain on stress source: dUdt - D2U/Re = s*(-D(A^2R)) + const(flux)
def gains(keys):
    X=[];S=[]
    for key in keys:
        Re=key[0];tr=TR[key];Rr=F[key];Us=np.array([r[2] for r in tr]);ts=np.array([r[0] for r in tr]);dUdt=np.gradient(Us,ts,axis=0)
        for k in range(0,len(tr),2):
            A=Rr[k,1];R=np.real(labd[(key,k)][1]);b=-(D@(A**2*R));a=D2@Us[k]/Re
            M=np.c_[b[2:-2],np.ones(len(b)-4)];s=np.linalg.lstsq(M,np.real(dUdt[k]-a)[2:-2],rcond=None)[0][0]
            X.append([np.log(A),(Re-5600)/300]);S.append(s)
    return np.array(X),np.clip(np.array(S),-1,3)
Xg,Sg=gains(train);Xgh,Sgh=gains(test)
mg=MLPRegressor(hidden_layer_sizes=(32,32),alpha=1e-3,max_iter=3000,random_state=0).fit(Xg,Sg)
print("gain held-out rms err %.3f (gain std %.3f)"%(np.sqrt(np.mean((mg.predict(Xgh)-Sgh)**2)),Sgh.std()))
def run4(key,dt=1.0,T=3400):
    Re,a0=key;A=TR[key][0][4];U=Ub.copy();t=0;rec=[];nxt=0;Mi,Ubv=mean_solver(Re,dt)
    for s in range(int(T/dt)):
        dU=U-Ub;x=mk(Re,dU);sig=msig.predict(x)[0]/1e3;Rb=mR.predict(x)[0]*Rs
        g=mg.predict(np.array([[np.log(A),(Re-5600)/300]]))[0]
        src=-g*(D@(A**2*Rb))
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U+dt*src))
        G=(4/3-WCC@Ua)/(dt*(WCC@Ubv));U=Ua+G*dt*Ubv
        A=A*np.exp(dt*sig);t+=dt
        if not np.isfinite(A) or A>2 or not np.isfinite(U).all(): return rec,t
        if t>=nxt: rec.append((t,A,U.copy(),sig));nxt+=5.0
    return rec,None
if __name__=="__main__":
    for k in test+train[:2]:
        rec,f=run4(k);print(k,"fail",f,metrics(k,rec) if rec else None)
