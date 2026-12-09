import numpy as np, scipy.linalg as sl, sys, time, pickle
from pp import cheb
import os
import os
FILT=float(os.environ.get('FILT','0'));AL=1.02056; N=48; M=int(os.environ.get("MM","4")); NX=int(os.environ.get("NXX","16"))
D,y=cheb(N);D2=D@D;I=np.eye(N+1);i0=np.argmin(abs(y-0.5))
def os_U(U,Re,al=AL,cg=None,pv=None):
    Upp=D2@U;L=D2-al**2*I
    A=-((L@L)/(1j*al*Re)-np.diag(U)@L+np.diag(Upp));B=L.astype(complex)
    for r in (0,1,N-1,N):A[r]=0;B[r]=0
    A[0,0]=1;A[N,N]=1;A[1]=D[0];A[N-1]=D[N]
    w,v=sl.eig(A,B);ok=np.isfinite(w)&(abs(w)<10);w=w[ok];v=v[:,ok]
    if pv is not None or cg is not None:
        cand=np.where((w.real>0.02)&(w.real<0.8)&(abs(w.imag)<0.3))[0]
        i=cand[np.argmax(w[cand].imag)]
    else: i=np.argmax(w.imag)
    return w[i],v[:,i]
_th=np.pi*np.arange(N+1)/N;_w=np.zeros(N+1);_v=np.ones(N-1);_w[0]=_w[N]=1/(N**2-1)
for _k in range(1,N//2): _v-=2*np.cos(2*_k*_th[1:-1])/(4*_k*_k-1)
_v-=np.cos(N*_th[1:-1])/(N**2-1);_w[1:-1]=2*_v/N
def EN(p): return float(np.sqrt(_w@(abs(D@p)**2+AL**2*abs(p)**2)))
def Jterm(P):
    n=np.arange(M+1)[:,None]*AL
    Z=(P@D2.T)-n**2*P
    def phys(X):
        F=np.zeros((NX//2+1,N+1),complex);F[:M+1]=X*NX;return np.fft.irfft(F,NX,axis=0)
    u=phys(P@D.T);v=phys(-1j*n*P);zx=phys(1j*n*Z);zy=phys(Z@D.T)
    return np.fft.rfft(u*zx+v*zy,axis=0)[:M+1]/NX
def build(Re,dt):
    Ainv=[];Bm=[];Ls=[]
    for n in range(M+1):
        k2=(n*AL)**2;L=D2-k2*I;L2=L@L
        A=L-dt/(2*Re)*L2;B=L+dt/(2*Re)*L2
        A=A.astype(complex)
        A[0]=0;A[0,0]=1;A[N]=0;A[N,N]=1;A[1]=D[0];A[N-1]=D[N]
        Ainv.append(np.linalg.inv(A));Bm.append(B);Ls.append(L)
    return Ainv,Bm
def truth(Re,a0,T,dt,out_every,tag):
    P=np.zeros((M+1,N+1),complex);P[0]=y-y**3/3
    c,v=os_U(1-y**2,Re);P[1]=v/v[i0]*a0
    Ainv,Bm=build(Re,dt);Jp=Jterm(P);rec=[];t=0
    nst=int(T/dt)
    for s in range(nst):
        J=Jterm(P)
        Jx=1.5*J-0.5*Jp if s>0 else J
        for n in range(M+1):
            r=Bm[n]@P[n]-dt*Jx[n]
            r[0]=2/3 if n==0 else 0;r[N]=-2/3 if n==0 else 0;r[1]=0;r[N-1]=0
            P[n]=Ainv[n]@r
        if FILT>0:
            for n in range(1,M+1): P[n]*=np.exp(-FILT*(n/M)**8*dt)
        Jp=J;t+=dt
        if s%out_every==0:
            rec.append((t,abs(P[1,i0]),(D@P[0]).copy(),np.abs(P[2,i0]) if M>=2 else 0,EN(P[1]),P.copy()))
            if not np.isfinite(abs(P[1,i0])) or abs(P[1,i0])>1: print("blowup",t);break
    pickle.dump(rec,open('truth5_%s.pkl'%tag,'wb'));return rec
if __name__=="__main__":
    Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);dt=float(sys.argv[4]);tag=sys.argv[5]
    t0=time.time();rec=truth(Re,a0,T,dt,int(10/dt),tag)
    print("done",time.time()-t0,[(round(r[0]),float("%.4g"%r[1])) for r in rec[::max(1,len(rec)//12)]])
