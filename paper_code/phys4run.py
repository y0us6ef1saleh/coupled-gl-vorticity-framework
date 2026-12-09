import warnings;warnings.filterwarnings("ignore")
from phys4 import *
import clos3 as C   # NOTE: clos3 sets MM=3 only if not already imported; phys4 imported first
import os
RLX=float(os.environ.get('RLX','0.5'))
def slave(P,Re,Om,n):
    U=np.real(D@P[0]);Upp=D2@U;Ln=Lm(n);P0=P.copy();P0[n]=0;S=Jterm(P0)[n]
    Lam=1j*n*AL*(np.diag(U)@Ln-np.diag(Upp));Mx=((Ln@Ln)/Re-Lam-1j*n*Om*Ln).astype(complex);r=S.copy();bcfix(Mx,r);return np.linalg.solve(Mx,r)
def run(Re,a0,T=3500,dt=0.05,out=10,nit=3):
    P=np.zeros((5,N+1),complex);P[0]=y-y**3/3;c,v=os_U(1-y**2,Re);P[1]=v/v[i0]*a0
    Ainv,Bm=build(Re,dt);Jp=None;rec=[];t=0
    for s in range(int(T/dt)):
        if not np.isfinite(P).all() or np.abs(P[1]).max()>1: rec.append((t,float('inf'),np.zeros(N+1)));break
        if np.abs(P[2]).max()>0:
            Om,_=omega(P,Re)
            for _ in range(nit):
                P[3]=RLX*slave(P,Re,Om,3)+(1-RLX)*P[3];P[4]=RLX*slave(P,Re,Om,4)+(1-RLX)*P[4]
        J=Jterm(P);Jx=1.5*J-0.5*Jp if Jp is not None else J
        for n in range(3):
            r=Bm[n]@P[n]-dt*Jx[n];r[0]=2/3 if n==0 else 0;r[N]=-2/3 if n==0 else 0;r[1]=0;r[N-1]=0;P[n]=Ainv[n]@r
        Jp=J;t+=dt
        if s%int(out/dt)==0: rec.append((t,EN(P[1]),np.real(D@P[0]).copy()))
    return rec
def err(rec,ref):
    ts=np.array([r[0] for r in ref]);e=[];m=[]
    for t,A,U in rec:
        j=np.argmin(abs(ts-t));e.append(abs(np.log(A/ref[j][4])) if np.isfinite(A) else np.inf);d=np.real(ref[j][2])-C.Ub;m.append(np.sqrt(C.WCC@(U-C.Ub-d)**2)/np.sqrt(C.WCC@d**2+1e-30))
    return len(rec)*10,max(e),np.mean(e[-20:]),np.mean(m[-20:])
if __name__=="__main__":
    k=(float(sys.argv[1]),float(sys.argv[2]));t0=time.time();rc=run(*k);ref=C.RAW[k]
    print("RES",k,"t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc,ref),"A_final %.4f ref %.4f"%(rc[-1][1],ref[-1][4]),"%.0fs"%(time.time()-t0),flush=True)
