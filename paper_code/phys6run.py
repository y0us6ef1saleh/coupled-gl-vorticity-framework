import warnings;warnings.filterwarnings("ignore")
from phys6 import *
import clos3 as C
REB=int(os.environ.get('REB','20'))
MS=td5.M
K=MS-2;NB=N+1
def joint(P,Re,Om,Gm=None):
    P0=P.copy();P0[3:]=0;J0=Jterm(P0)[3:MS+1];S=J0.reshape(-1)
    if Gm is None:
        Gm=np.zeros((K*NB,K*NB),complex)
        for n in range(3,MS+1):
            for j in range(NB):
                Q=P0.copy();Q[n,j]=1.0;Gm[:,(n-3)*NB+j]=(Jterm(Q)[3:MS+1]-J0).reshape(-1)
    Mx=-Gm.copy()
    for n in range(3,MS+1):
        Ln=Lm(n);sl=slice((n-3)*NB,(n-2)*NB);Mx[sl,sl]+=(Ln@Ln)/Re-1j*n*Om*Ln
    rhs=S.copy()
    for b in range(K):
        o=b*NB
        for r in (0,N):Mx[o+r]=0;Mx[o+r,o+r]=1;rhs[o+r]=0
        Mx[o+1]=0;Mx[o+1,o:o+NB]=D[0];rhs[o+1]=0
        Mx[o+N-1]=0;Mx[o+N-1,o:o+NB]=D[N];rhs[o+N-1]=0
    x=np.linalg.solve(Mx,rhs);return x.reshape(K,NB),Gm
def run(Re,a0,T=3500,dt=0.05,out=10):
    P=np.zeros((MS+1,N+1),complex);P[0]=y-y**3/3;c,v=os_U(1-y**2,Re);P[1]=v/v[i0]*a0
    Ainv,Bm=build(Re,dt);Jp=None;rec=[];t=0;Gm=None
    for s in range(int(T/dt)):
        if not np.isfinite(P).all() or np.abs(P[1]).max()>1: rec.append((t,float('inf'),np.zeros(N+1)));break
        if np.abs(P[2]).max()>0:
            Om,_=omega(P,Re)
            X,Gm=joint(P,Re,Om,None if (s%REB==0 or Gm is None) else Gm);P[3:]=X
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
    k=(float(sys.argv[1]),float(sys.argv[2]));T=float(sys.argv[3]);t0=time.time();rc=run(*k,T=T);ref=C.RAW[k]
    print("J5",k,"t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc,ref),"A_end %.4f"%rc[-1][1],"%.0fs"%(time.time()-t0),flush=True)
