from clos3 import *
import sys,time,os
TAU=float(os.environ.get('TAU','5'))
def run(Re,a0,T=3500,dt=0.05,out=10,closure=True):
    P=np.zeros((4,N+1),complex);P[0]=y-y**3/3
    c,v=os_U(1-y**2,Re);P[1]=v/v[i0]*a0
    Ainv,Bm=build(Re,dt);Jp=None;rec=[];t=0
    for s in range(int(T/dt)):
        if not np.isfinite(P).all() or np.abs(P[1]).max()>1: rec.append((t,float('inf'),np.real(D@P[0]*0)));break
        if closure:
            T_,th=tilde(P);tgt=psi3((cat(T_[2]),np.real(D@P[0])-Ub,EN(P[1]),Re))*np.exp(3j*th);P[3]=P[3]+(dt/TAU)*(tgt-P[3]) if s>0 else tgt
        else: P[3]=0
        J=Jterm(P);Jx=1.5*J-0.5*Jp if Jp is not None else J
        for n in range(3):
            r=Bm[n]@P[n]-dt*Jx[n];r[0]=2/3 if n==0 else 0;r[N]=-2/3 if n==0 else 0;r[1]=0;r[N-1]=0;P[n]=Ainv[n]@r
        Jp=J;t+=dt
        if s%int(out/dt)==0:
            rec.append((t,EN(P[1]),np.real(D@P[0]).copy()))
            if not np.isfinite(rec[-1][1]) or rec[-1][1]>1: break
    return rec
if __name__=="__main__":
    k=(float(sys.argv[1]),float(sys.argv[2]));t0=time.time();rc=run(*k);rb=run(*k,closure=False)
    ref=RAW[k];ts=np.array([r[0] for r in ref])
    def err(rec):
        e=[];m=[]
        for t,A,U in rec:
            j=np.argmin(abs(ts-t));e.append(abs(np.log(A/ref[j][4])));d=np.real(ref[j][2])-Ub;m.append(np.sqrt(WCC@(U-Ub-d)**2)/np.sqrt(WCC@d**2+1e-30))
        return len(rec)*10,max(e),np.mean(e[-20:]),np.mean(m[-20:])
    print(k,"time %.0fs"%(time.time()-t0));print(" M=2 + learned psi3: t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc));print(" M=2 no closure:     t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rb))
    print(" A_final ref %.4f closure %.4f noclosure %.4f"%(ref[-1][4],rc[-1][1],rb[-1][1]))
