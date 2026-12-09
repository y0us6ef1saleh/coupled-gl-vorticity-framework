from m8model import *
def run(key,dt=2.0,T=3400):
    Re=key[0];A=L[key][0][1];U=Ub.copy();Mi,Ubv=mean_solver(Re,dt);bcm=(np.arange(N+1)==0)|(np.arange(N+1)==N)
    rec=[];t=0;nxt=0
    for s in range(int(T/dt)):
        x=feat(U-Ub,A,Re);S=stress(x);g=dlog(x)
        Ua=Mi@np.where(bcm,0,U+dt*(-(D@S)));G=(4/3-WCC@Ua)/(dt*(WCC@Ubv));U=Ua+G*dt*Ubv
        A=A*np.exp(dt*g);t+=dt
        if not np.isfinite(A) or A>1: return rec,t
        if t>=nxt: rec.append((t,A,U.copy()));nxt+=10
    return rec,None
def score(key,rec):
    tr=L[key];ts=np.array([r[0] for r in tr]);e=[];m=[]
    for t,A,U in rec:
        j=np.argmin(abs(ts-t));e.append(abs(np.log(A/tr[j][1])));dT=tr[j][2]-Ub;m.append(np.sqrt(WCC@np.real(U-Ub-dT)**2)/np.sqrt(WCC@np.real(dT)**2+1e-30))
    return np.max(e),np.mean(e[-20:]),np.mean(m[-20:])
if __name__=="__main__":
    for k in tst+trn[:3]:
        rec,f=run(k);tag="TEST" if k in tst else "train"
        print(tag,k,"fail",f,"t_end",rec[-1][0] if rec else 0,"maxlogAerr %.2f final logAerr %.3f final meanflow relerr %.3f"%score(k,rec) if rec else "")
