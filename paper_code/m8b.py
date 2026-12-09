from m8model import *
import m8roll
def XS(keys):
    X=[];S=[];H=[]
    for k in keys:
        for r in L[k]:
            if not (np.isfinite(r[3]) and np.isfinite(r[4])): continue
            X.append(feat(r[2]-Ub,r[1],k[0]));S.append(r[3]);H.append((r[4]-r[3])/r[1]**2)
    return np.array(X),np.array(S),np.array(H)
X,Sg,H=XS(trn);Xs,Sgs,Hs=XS(tst)
Xc=X[:,[0,1,2,3,4,5,7]];Xcs=Xs[:,[0,1,2,3,4,5,7]]   # sigma features: coefs + Re (no logA)
s1=StandardScaler().fit(Xc)
msg=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-4,max_iter=3000,random_state=0).fit(s1.transform(Xc),Sg*1e3)
print("sigma held-out rms err %.2e (signal %.2e)"%(np.sqrt(np.mean((msg.predict(s1.transform(Xcs))/1e3-Sgs)**2)),Sgs.std()))
big=np.exp(X[:,6])>0.025;bigs=np.exp(Xs[:,6])>0.025;s2=StandardScaler().fit(X[big]);hs=H[big].std()
mh=MLPRegressor(hidden_layer_sizes=(32,32),alpha=1e-3,max_iter=3000,random_state=0).fit(s2.transform(X[big]),H[big]/hs)
ph=mh.predict(s2.transform(Xs[bigs]))*hs;rA=ph*np.exp(Xs[bigs,6])**2;tA=Hs[bigs]*np.exp(Xs[bigs,6])**2
print("r_A (A>0.025) held-out rms err %.2e vs signal %.2e"%(np.sqrt(np.mean((rA-tA)**2)),tA.std()))
def dl(x):
    sg=msg.predict(s1.transform(x[[0,1,2,3,4,5,7]][None]))[0]/1e3
    A=np.exp(x[6]);h=mh.predict(s2.transform(x[None]))[0]*hs if A>0.015 else 0.0
    return sg+h*A**2*min(1.0,(A-0.015)/0.01 if A>0.015 else 0)
m8roll.dlog=dl;import m8model;m8model.dlog=dl
if __name__=="__main__":
    for k in tst+trn[:3]:
        rec,f=m8roll.run(k,dt=2.0);tag="TEST" if k in tst else "train"
        print(tag,k,"fail",f,"t_end",rec[-1][0] if rec else 0,"maxlogAerr %.2f final logAerr %.3f final meanflow relerr %.3f"%m8roll.score(k,rec) if rec else "")
