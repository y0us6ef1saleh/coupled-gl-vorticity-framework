import sys,pickle,numpy as np,warnings,time;warnings.filterwarnings("ignore")
from red3d import Red
from cmp3d import y,ys,w
R=pickle.load(open(sys.argv[1],'rb'));Re=float(sys.argv[2]);times=[int(x) for x in sys.argv[3].split(',')]
dyn=[(1,1),(0,2),(0,4),(0,6),(0,8)]
sets={'sl{13}':[(1,3)],'sl{13,15}':[(1,3),(1,5)],'sl{13,15,17}':[(1,3),(1,5),(1,7)]}
def err(a,b): return np.sqrt(w@abs(a-b)**2)/np.sqrt(w@abs(b)**2)
for name,sl in sets.items():
    red=Red(Re,dyn,sl,64,26,0.05,200)
    print("==",name)
    for t in times:
        X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V0,E0=X
        keys=dyn+sl
        V={k:V0[k].copy() for k in keys};E={k:E0[k].copy() for k in keys}
        red.Om=red.omega(U,V,E)
        red.J=None;t0=time.time();red.solve_slaved(U,V,E,True)
        print(" t=%d Om=%+.4f "%(t,red.Om)+" | ".join("%s |true|=%.1e relerr %.2f"%(k,abs(V0[k][ys]),err(V[k],V0[k])) for k in sl),"%.0fs"%(time.time()-t0),flush=True)
