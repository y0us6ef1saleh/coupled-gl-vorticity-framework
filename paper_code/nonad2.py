import numpy as np,pickle
from multiprocessing import Pool
from pert import *
F=pickle.load(open('feat.pkl','rb'))
test=[(5650.0,0.004),(5650.0,0.008),(5500.0,0.006),(5850.0,0.004)]
TR={k:pickle.load(open('truth_h_%d_%g.pkl'%k,'rb')) for k in test}
def rollout(args):
    key,use,dt,T=args;Re,a0=key;tr=TR[key];A=tr[0][4];U=1-y**2;t=0;rec=[];nxt=0;pv=None;cg=None;fail=None
    Mi=I-dt*D2/Re;Mi=Mi.copy();Mi[0]=0;Mi[0,0]=1;Mi[N]=0;Mi[N,N]=1;Mi=np.linalg.inv(Mi)
    one=np.ones(N+1);one[0]=0;one[N]=0;Ub=Mi@one
    th=np.pi*np.arange(N+1)/N;w=np.zeros(N+1);v=np.ones(N-1);w[0]=w[N]=1/(N**2-1)
    for k in range(1,N//2): v-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
    v-=np.cos(N*th[1:-1])/(N**2-1);w[1:-1]=2*v/N
    for s in range(int(T/dt)):
        try: c,ph,pl,Am,Bm=mode(U,Re,pv,cg)
        except (ValueError,IndexError): fail=t;break
        p0=norm(ph,pv);cg=c;pv=p0;sig=AL*c.imag
        Rxy=2*A**2*AL*np.real(1j*(D@p0)*np.conj(p0))
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U-dt*(D@Rxy)))
        G=(4/3-w@Ua)/(dt*(w@Ub));Un=Ua+G*dt*Ub
        kap=0.0
        if use: kap=kappa(U,Re,(Un-U)/dt,c,ph,pl,Am,Bm)[0]
        U=Un;A=A*np.exp(dt*(sig+kap));t+=dt
        if not np.isfinite(A) or A>2: fail=t;break
        if t>=nxt: rec.append((t,A,U.copy(),sig,kap));nxt+=5.0
    return key,rec,fail
if __name__=="__main__":
    pool=Pool(2)
    for use in (False,True):
        for key,rec,fail in pool.map(rollout,[(k,use,1.0,3400) for k in test]):
            tr=TR[key];n=min(len(rec),len(tr))
            At=np.array([r[4] for r in tr[:n]]);Ar=np.array([r[1] for r in rec[:n]])
            Ut=np.array([r[2] for r in tr[:n]]);Ur=np.array([r[2] for r in rec[:n]])
            e=np.sqrt(np.mean(np.log(Ar/At)**2));eU=np.sqrt(np.sum((Ur-Ut)**2)/np.sum((Ut-(1-y**2))**2))
            print("kappa" if use else "plain",key,"logA err %.3f | final A %.4f vs %.4f | mean-flow err %.3f | max|kappa| %.1e | fail %s"%(e,Ar[-1],At[-1],eU,max(abs(r[4]) for r in rec),fail),flush=True)
