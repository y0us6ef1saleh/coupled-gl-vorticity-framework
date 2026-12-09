import os,sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
sys.argv=['c1.py','9500','2e-4','0','1.0','10','ap']
src=open('c1.py').read().split("U,V,E,c=ts.init(a0)")[0]
src=src.replace("    return lam[best],Vs,Es","    Vi=np.linalg.inv(Vec);psi=Vi[best]*Vec[ys,best]\n    return lam[best],Vs,Es,psi,x")
exec(src)
R=pickle.load(open('tr_S45e.pkl','rb'));byt={int(r[0]):r for r in R}
print("t | lag_true=gT-gC1 | geo(-Re psi.dphi/dt) for dt=10 | ratio")
for t in range(100,1010,50):
    out=[]
    for tt in (t-10,t):
        _,U,V0,E0=byt[tt];V={m:V0[m].copy() for m in allm};E={m:E0[m].copy() for m in allm}
        gt=D.growth(U,V,E);lam,Vs,Es,psi,x=eigvec(U,V,E,gt.imag);out.append((lam,x,psi,gt))
    (l0,x0,p0,_),(l1,x1,p1,gt)=out
    dx=(x1-x0)/10.0;geo=-(0.5*(p0+p1))@dx
    # C1 growth at t for lag_true
    _,U,V0,E0=byt[t];V={m:V0[m].copy() for m in allm};E={m:E0[m].copy() for m in allm}
    ph=V0[(1,1)][ys]/abs(V0[(1,1)][ys]);amp=abs(V0[(1,1)][ys])
    for m in pert: V[m]=amp*Vs[m]*ph;E[m]=amp*Es[m]*ph
    red.Om=gt.imag;red.solve_slaved(U,V,E,True);g1=D.growth(U,V,E)
    lag=gt.real-g1.real
    print("%4d | %+.3e | %+.3e (imag %+.2e) | %.2f"%(t,lag,geo.real,geo.imag,geo.real/lag if abs(lag)>1e-12 else 0),flush=True)
