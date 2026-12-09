import numpy as np,pickle,sys,scipy.linalg as sl
from multiprocessing import Pool
from red import *
F=pickle.load(open('feat.pkl','rb'))
test=[(5650.0,0.004),(5650.0,0.008),(5500.0,0.006),(5850.0,0.004)]
TR={k:pickle.load(open('truth_h_%d_%g.pkl'%k,'rb')) for k in F}
Bm0=(D2-AL**2*I).astype(complex)
def os_lr(U,Re,cg,pv):
    Upp=D2@U;L=D2-AL**2*I
    A=-((L@L)/(1j*AL*Re)-np.diag(U)@L+np.diag(Upp));B=L.astype(complex)
    for r in (0,1,N-1,N):A[r]=0;B[r]=0
    A[0,0]=1;A[N,N]=1;A[1]=D[0];A[N-1]=D[N]
    w,vl,vr=sl.eig(A,B,left=True,right=True);ok=np.isfinite(w)&(abs(w)<10)
    cand=np.where(ok&(w.real>0.02)&(w.real<0.8)&(abs(w.imag)<0.3))[0]
    if pv is not None and len(cand)>0:
        vn=vr[:,cand]/np.linalg.norm(vr[:,cand],axis=0);ov=abs(np.conj(pv/np.linalg.norm(pv))@vn);i=cand[np.argmax(ov)]
    else: i=cand[np.argmax(w[cand].imag)]
    return w[i],vr[:,i],vl[:,i],B
def rollout(args):
    key,nonad,dt,T=args;Re,a0=key;tr=TR[key];A=tr[0][4]
    U=1-y**2;t=0;rec=[];cg=None;pv=None;nxt=0;phprev=None
    Mi=I-dt*D2/Re;Mi=Mi.copy();Mi[0]=0;Mi[0,0]=1;Mi[N]=0;Mi[N,N]=1;Mi=np.linalg.inv(Mi)
    one=np.ones(N+1);one[0]=0;one[N]=0;Ub=Mi@one
    th=np.pi*np.arange(N+1)/N;w=np.zeros(N+1);v=np.ones(N-1);w[0]=w[N]=1/(N**2-1)
    for k in range(1,N//2): v-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
    v-=np.cos(N*th[1:-1])/(N**2-1);w[1:-1]=2*v/N;failed=None
    for s in range(int(T/dt)):
        try: c,ph,ph_l,B=os_lr(U,Re,cg,pv)
        except (ValueError,IndexError): failed=t;break
        ph=ph/EN(ph)
        if phprev is None: ph=ph*np.exp(-1j*np.angle(ph[i0]))
        else: ph=ph*np.exp(-1j*np.angle(np.conj(phprev)@ph))
        ovl=0 if phprev is None else abs(np.conj(phprev)@ph)/(np.linalg.norm(phprev)*np.linalg.norm(ph))
        cg=c;pv=ph
        sig=AL*c.imag;kap=0.0
        if nonad and phprev is not None and ovl>0.98:
            dph=(ph-phprev)/dt;kap=np.real(-(np.conj(ph_l)@(B@dph))/(np.conj(ph_l)@(B@ph)))
        phprev=ph
        Rxy=2*A**2*AL*np.real(1j*(D@ph)*np.conj(ph))
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U-dt*(D@Rxy)))
        G=(4/3-w@Ua)/(dt*(w@Ub));U=Ua+G*dt*Ub
        A=A*np.exp(dt*(sig+kap));t+=dt
        if not np.isfinite(A) or A>2: failed=t;break
        if t>=nxt: rec.append((t,A,U.copy(),sig,kap));nxt+=5.0
    return key,rec,failed
if __name__=="__main__":
    pool=Pool(2)
    for nonad in (False,True):
        res=pool.map(rollout,[(k,nonad,1.0,3400) for k in test])
        for key,rec,fail in res:
            tr=TR[key];n=min(len(rec),len(tr))
            At=np.array([r[4] for r in tr[:n]]);Ar=np.array([r[1] for r in rec[:n]])
            Ut=np.array([r[2] for r in tr[:n]]);Ur=np.array([r[2] for r in rec[:n]])
            e=np.sqrt(np.mean(np.log(Ar/At)**2));eU=np.sqrt(np.sum((Ur-Ut)**2)/np.sum((Ut-(1-y**2))**2))
            kap=np.array([r[4] for r in rec[:n]])
            print("nonad" if nonad else "plain",key,"logA err %.3f | final A %.4f vs %.4f | mean-flow err %.3f | max|kappa| %.2e | fail %s"%(e,Ar[-1],At[-1],eU,abs(kap).max(),fail),flush=True)
