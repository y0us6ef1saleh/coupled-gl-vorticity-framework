import os,sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
sys.argv=['c1.py','9500','2e-4','0','1.0','10','ap']
exec(open('c1.py').read().split("U,V,E,c=ts.init(a0)")[0])
R=pickle.load(open('tr_S45e.pkl','rb'));print("t |A| | Re g_true  Re g_C1  lam_lin  (g_true-g_C1)=lag | shape err (1,1)  sideband ratio (1,3) true/eig")
def err(a,b): return np.sqrt(w@abs(a-b)**2)/np.sqrt(w@abs(b)**2)
tgt=-0.1855;rows=[]
for X in R:
    t,U,V0,E0=X
    if t<50 or int(t)%50: continue
    V={m:V0[m].copy() for m in allm};E={m:E0[m].copy() for m in allm}
    gt=D.growth(U,V,E)
    lam,Vs,Es=eigvec(U,V,E,gt.imag)
    ph=V0[(1,1)][ys]/abs(V0[(1,1)][ys]);amp=abs(V0[(1,1)][ys])
    for m in pert: V[m]=amp*Vs[m]*ph;E[m]=amp*Es[m]*ph
    red.Om=gt.imag;red.solve_slaved(U,V,E,True);g1=D.growth(U,V,E)
    # also true harmonics but eigen-shaped wave
    se=err(V0[(1,1)]/ph,amp*Vs[(1,1)]);r13=abs(V0[(1,3)][ys])/(abs(amp*Vs[(1,3)][ys])+1e-30)
    print("%4d %.2e | %+.3e %+.3e %+.3e %+.3e | %.3f  %.2f"%(t,amp,gt.real,g1.real,lam.real,gt.real-g1.real,se,r13),flush=True)
