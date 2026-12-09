import numpy as np,pickle,sys,time
from multiprocessing import Pool
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from red import *
F=pickle.load(open('feat.pkl','rb'))
test=[(5650.0,0.004),(5650.0,0.008),(5500.0,0.006),(5850.0,0.004)]
train=[k for k in F if k not in test]
TR={k:pickle.load(open('truth_h_%d_%g.pkl'%k,'rb')) for k in F}
def feats(A,dU,sg,Re): return np.array([np.log(A),dU,sg*1e3,(Re-5772.22)/300.0])
def fit(X,Y,seeds=3):
    X=np.array(X);Y=np.array(Y);sx=StandardScaler().fit(X);sy=Y.std()
    nets=[MLPRegressor(hidden_layer_sizes=(24,24),activation='tanh',max_iter=3000,alpha=1e-3,random_state=s).fit(sx.transform(X),Y/sy) for s in range(seeds)]
    return sx,sy,nets
def gfun(model,A,dU,sg,Re):
    sx,sy,nets=model;x=sx.transform(feats(A,dU,sg,Re)[None]);return float(np.mean([n.predict(x)[0] for n in nets])*sy)
def rollout(args):
    key,model,dt,T=args;Re,a0=key;tr=TR[key];A=tr[0][4]
    U=1-y**2;t=0;rec=[];cg=None;pv=None;nxt=0;samples=[]
    Mi=I-dt*D2/Re;Mi=Mi.copy();Mi[0]=0;Mi[0,0]=1;Mi[N]=0;Mi[N,N]=1;Mi=np.linalg.inv(Mi)
    one=np.ones(N+1);one[0]=0;one[N]=0;Ub=Mi@one
    th=np.pi*np.arange(N+1)/N;w=np.zeros(N+1);v=np.ones(N-1);w[0]=w[N]=1/(N**2-1)
    for k in range(1,N//2): v-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
    v-=np.cos(N*th[1:-1])/(N**2-1);w[1:-1]=2*v/N
    Rtr=F[key];lnAt=np.log(Rtr[:,1]);dlt=Rtr[:,2];kp=0;failed=None
    for s in range(int(T/dt)):
        try:
            c,ph=os_U(U,Re,cg=cg,pv=pv);ph=ph/EN(ph);ph=ph*np.exp(-1j*np.angle(ph[i0]));cg=c;pv=ph
        except ValueError:
            failed=t;break
        sig=AL*c.imag;dU=np.abs(U-(1-y**2)).max()
        r=gfun(model,A,dU,sig,Re)*A**2 if (model is not None and A>0.006) else 0.0
        if A>0.006 and s%5==0:
            kk=kp+int(np.argmin(abs(lnAt[kp:]-np.log(A))));kp=kk
            samples.append((feats(A,dU,sig,Re),(dlt[kk]-sig)/A**2))
        Rxy=2*A**2*AL*np.real(1j*(D@ph)*np.conj(ph))
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U-dt*(D@Rxy)))
        G=(4/3-w@Ua)/(dt*(w@Ub));U=Ua+G*dt*Ub
        A=A*np.exp(dt*(sig+r));t+=dt
        if not np.isfinite(A) or A>2: failed=t;break
        if t>=nxt: rec.append((t,A,U.copy()));nxt+=5.0
    return key,rec,samples,failed
def evaluate(model,label,pool):
    res=pool.map(rollout,[(k,model,1.0,3400) for k in test]);out=[]
    for key,rec,_,fail in res:
        tr=TR[key];n=min(len(rec),len(tr))
        At=np.array([r[4] for r in tr[:n]]);Ar=np.array([r[1] for r in rec[:n]])
        Ut=np.array([r[2] for r in tr[:n]]);Ur=np.array([r[2] for r in rec[:n]])
        e=np.sqrt(np.mean(np.log(Ar/At)**2));eU=np.sqrt(np.sum((Ur-Ut)**2)/np.sum((Ut-(1-y**2))**2))
        out.append((key,e,Ar[-1],At[-1],eU,fail));print(label,key,"rms logA err %.3f | final A %.4f vs truth %.4f | mean-flow err %.3f | fail %s"%(e,Ar[-1],At[-1],eU,fail),flush=True)
    return out
if __name__=="__main__":
    sx,sy,nets=pickle.load(open('closure.pkl','rb'));model=(sx,sy,nets)
    X=[];Y=[]
    for k in train:
        for t,A,dl,sg,cr,dU in F[k][5:-5]:
            if A>=0.006: X.append(feats(A,dU,sg,k[0]));Y.append((dl-sg)/A**2)
    pool=Pool(8);hist=[]
    hist.append(evaluate(model,"iter0",pool))
    for it in range(1,5):
        res=pool.map(rollout,[(k,model,1.0,3400) for k in train])
        nb=0
        for key,rec,samples,fail in res:
            for x,yv in samples:
                if np.all(np.isfinite(x)) and np.isfinite(yv) and abs(yv)<1e4: X.append(x);Y.append(yv);nb+=1
        model=fit(X,Y);print("iter",it,"added",nb,"total",len(X),flush=True)
        hist.append(evaluate(model,"iter%d"%it,pool))
        pickle.dump((model,hist),open('dagger_out.pkl','wb'))
