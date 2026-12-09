import sys,pickle,numpy as np,warnings,time;warnings.filterwarnings("ignore")
from red3d import Red
from cmp3d import y,ys,w
R=pickle.load(open(sys.argv[1],'rb'));Re=float(sys.argv[2]);times=[int(x) for x in sys.argv[3].split(',')]
allm=list(R[0][2].keys())
def err(a,b): return np.sqrt(w@abs(a-b)**2)/np.sqrt(w@abs(b)**2)
for name,sl in [('sl{(2,0),(2,2)}',[(2,0),(2,2)]),('sl{n=2 all}',[m for m in allm if m[0]==2])]:
    dyn=[m for m in allm if m not in sl]
    red=Red(Re,dyn,sl,64,8,0.05,200)
    print("==",name)
    for t in times:
        X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V0,E0=X
        V={k:V0[k].copy() for k in allm};E={k:E0[k].copy() for k in allm}
        red.Om=red.omega(U,V,E);red.J=None;red.solve_slaved(U,V,E,True)
        print(" t=%d Om=%+.4f "%(t,red.Om)+" | ".join("%s |true|=%.1e (ratio %.2f, shape err %.2f)"%(k,abs(V0[k][ys]),abs(V[k][ys])/abs(V0[k][ys]),err(V[k],V0[k])) for k in sl[:3]),flush=True)
