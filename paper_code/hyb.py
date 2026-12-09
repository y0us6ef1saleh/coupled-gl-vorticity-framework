import numpy as np,pickle,sys
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from red import *
F=pickle.load(open('feat.pkl','rb'))
test=[(5650.0,0.004),(5650.0,0.008),(5500.0,0.006),(5850.0,0.004)]
def feats(A,dU,sg,Re): return np.array([np.log(A),dU,sg*1e3,(Re-5772.22)/300.0])
X=[];Yg=[]
for (Re,a0),R in F.items():
    if (Re,a0) in test: continue
    for t,A,dl,sg,cr,dU in R[5:-5]:
        if A<0.006: continue
        X.append(feats(A,dU,sg,Re));Yg.append((dl-sg)/A**2)
X=np.array(X);Yg=np.array(Yg);sx=StandardScaler().fit(X);sy=Yg.std();
nets=[MLPRegressor(hidden_layer_sizes=(24,24),activation='tanh',max_iter=3000,alpha=1e-3,random_state=s).fit(sx.transform(X),Yg/sy) for s in range(3)]
def g(A,dU,sg,Re):
    x=sx.transform(feats(A,dU,sg,Re)[None]);return float(np.mean([n.predict(x)[0] for n in nets])*sy)
# offline residual fit quality on test cases
for key in test:
    R=F[key];m=R[:,1]>0.006;P=np.array([g(r[1],r[5],r[3],key[0])*r[1]**2 for r in R[m]]);T=R[m,2]-R[m,3]
    print("offline test",key,"resid corr=%.3f rmse=%.2e (resid rms %.2e)"%(np.corrcoef(P,T)[0,1],np.sqrt(np.mean((P-T)**2)),np.sqrt(np.mean(T**2))))
pickle.dump((sx,sy,nets),open('closure.pkl','wb'))
def rollout(Re,A0,T,dt,use_g):
    U=1-y**2;A=A0;t=0;rec=[];cg=None;pv=None;nxt=0
    Mi=I-dt*D2/Re;Mi=Mi.copy();Mi[0]=0;Mi[0,0]=1;Mi[N]=0;Mi[N,N]=1;Mi=np.linalg.inv(Mi)
    one=np.ones(N+1);one[0]=0;one[N]=0;Ub=Mi@one
    th=np.pi*np.arange(N+1)/N;w=np.zeros(N+1);v=np.ones(N-1);w[0]=w[N]=1/(N**2-1)
    for k in range(1,N//2): v-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
    v-=np.cos(N*th[1:-1])/(N**2-1);w[1:-1]=2*v/N
    for s in range(int(T/dt)):
        try:
            c,ph=os_U(U,Re,cg=cg,pv=pv);ph=ph/EN(ph);ph=ph*np.exp(-1j*np.angle(ph[i0]));cg=c;pv=ph
        except ValueError:
            rec.append((-t,A,U.copy()));break
        sig=AL*c.imag;dU=np.abs(U-(1-y**2)).max()
        r=g(A,dU,sig,Re)*A**2 if (use_g and A>0.006) else 0.0
        Rxy=2*A**2*AL*np.real(1j*(D@ph)*np.conj(ph))
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U-dt*(D@Rxy)))
        G=(4/3-w@Ua)/(dt*(w@Ub));U=Ua+G*dt*Ub
        A=A*np.exp(dt*(sig+r));t+=dt
        if t>=nxt: rec.append((t,A,U.copy()));nxt+=5.0
    return rec
if __name__=="__main__":
    out={}
    nets_loaded=True
    for key in test:
        Re,a0=key;tr=pickle.load(open('truth_h_%d_%g.pkl'%(Re,a0),'rb'))
        A0=tr[0][4]
        for ug in (False,True):
            rc=rollout(Re,A0,3400,1.0,ug);out[(key,ug)]=rc
            fail=rc[-1][0]<0;tf=-rc[-1][0] if fail else None
            if fail: rc=rc[:-1]
            n=min(len(rc),len(tr))
            At=np.array([r[4] for r in tr[:n]]);Ar=np.array([r[1] for r in rc[:n]])
            Ut=np.array([r[2] for r in tr[:n]]);Ur=np.array([r[2] for r in rc[:n]])
            relA=np.sqrt(np.mean((np.log(Ar/At))**2))
            relU=np.sqrt(np.sum((Ur-Ut)**2)/np.sum((Ut-(1-y**2))**2))
            print(key,"hybrid" if ug else "E1-E2 only","FAILED at t=%s"%tf if fail else "ok","| rms log(A/A_truth)=%.3f | final A %.4f vs truth %.4f | mean-flow rel L2 of distortion=%.3f"%(relA,Ar[-1],At[-1],relU),flush=True)
    pickle.dump(out,open('hyb_out.pkl','wb'))
