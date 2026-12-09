import numpy as np,pickle
from pert import *
F=pickle.load(open('feat.pkl','rb'))
test=[(5650.0,0.004),(5650.0,0.008),(5500.0,0.006),(5850.0,0.004)]
train=[k for k in F if k not in test]
TR={k:pickle.load(open('truth_h_%d_%g.pkl'%k,'rb')) for k in F}
Ub=1-y**2
_bc=np.ones(N+1,bool);_bc[[0,1,N-1,N]]=False
th_=np.pi*np.arange(N+1)/N;WCC=np.zeros(N+1);_v=np.ones(N-1);WCC[0]=WCC[N]=1/(N**2-1)
for _k in range(1,N//2): _v-=2*np.cos(2*_k*th_[1:-1])/(4*_k*_k-1)
_v-=np.cos(N*th_[1:-1])/(N**2-1);WCC[1:-1]=2*_v/N
def basis(Re):
    c,ph,pl,A,B=mode(Ub,Re);ph=norm(ph);den=np.conj(pl)@(B@ph)
    lp=np.conj(pl)*_bc
    g=(lp*(Lm@ph))/den-((lp*ph)@D2)/den          # delta c = g . dU
    Rb=2*AL*np.real(1j*(D@ph)*np.conj(ph))        # <u'v'> = A^2 Rb  (A = energy amplitude)
    return dict(c=c,sig=AL*c.imag,g=g,Rb=Rb,ph=ph)
def linsig(bs,dU): return bs['sig']+AL*np.imag(bs['g']@dU)
def mean_solver(Re,dt):
    Mi=I-dt*D2/Re;Mi=Mi.copy();Mi[0]=0;Mi[0,0]=1;Mi[N]=0;Mi[N,N]=1;Mi=np.linalg.inv(Mi)
    one=np.ones(N+1);one[0]=0;one[N]=0;return Mi,Mi@one
def rollout(key,dt=1.0,T=3400,closure=None,bs=None,ms=None):
    Re,a0=key;A=TR[key][0][4];U=Ub.copy();t=0;rec=[];nxt=0
    bs=bs or basis(Re);Mi,Ubv=ms or mean_solver(Re,dt)
    for s in range(int(T/dt)):
        dU=U-Ub;sig=linsig(bs,dU);rA=0.0;sU=0.0
        if closure is not None: rA,sU=closure(A,dU,Re,sig)
        Rxy=A**2*bs['Rb']
        src=-(D@Rxy)+sU
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U+dt*src))
        G=(4/3-WCC@Ua)/(dt*(WCC@Ubv));U=Ua+G*dt*Ubv
        A=A*np.exp(dt*(sig+rA));t+=dt
        if not np.isfinite(A) or A>2: return rec,t
        if t>=nxt: rec.append((t,A,U.copy(),sig));nxt+=5.0
    return rec,None
def metrics(key,rec,tmax=None):
    tr=TR[key];n=min(len(rec),len(tr))
    if tmax: n=min(n,int(tmax/5))
    At=np.array([r[4] for r in tr[:n]]);Ar=np.array([r[1] for r in rec[:n]])
    Ut=np.array([r[2] for r in tr[:n]]);Ur=np.array([r[2] for r in rec[:n]])
    return np.sqrt(np.mean(np.log(Ar/At)**2)),Ar[-1],At[-1],np.sqrt(np.sum((Ur-Ut)**2)/np.sum((Ut-Ub)**2))
if __name__=="__main__":
    # accuracy of first-order frozen-adjoint sigma vs exact sigma[U_truth]
    for key in test+train[:3]:
        bs=basis(key[0]);R=F[key];tr=TR[key]
        ex=R[:,3];lin=np.array([linsig(bs,r[2]-Ub) for r in tr])
        m=R[:,1]>0.006
        print(key,"sigma_b=%.2e | rms err of Delta-sigma_lin vs exact: %.2e (rms exact Delta %.2e) | max|dU| %.3f"%(bs['sig'],np.sqrt(np.mean((lin-ex)[m]**2)),np.sqrt(np.mean((ex-bs['sig'])[m]**2)),R[:,5].max()))
    for key in test:
        rec,fail=rollout(key);e=metrics(key,rec);print("frozen E1-E2",key,"logA err %.3f | final A %.4f vs %.4f | mean-flow err %.3f | fail %s"%(e+(fail,)))
