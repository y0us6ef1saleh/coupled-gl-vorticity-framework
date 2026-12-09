import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from e1diag import *
Re=float(sys.argv[1]);f=sys.argv[2];times=[int(x) for x in sys.argv[3].split(',')]
R=pickle.load(open(f,'rb'));modes=list(R[0][2].keys());D=Diag(Re,modes,8);ts=D.ts
def keep(V,E,pred): return {k:(v if pred(k) else 0*v) for k,v in V.items()},{k:(v if pred(k) else 0*v) for k,v in E.items()}
def nrm(a): return np.sqrt(w@abs(a)**2)
print("E2 closure a priori: relative error of forcing on x-averaged flow when only the (1,1) wave pair acts (rest of the waves dropped)")
print("  t    |A|     mean h0: err    (0,2): err      (0,4): err     | err if (1,1)+(1,3..7) kept: h0 (0,2)")
for t in times:
    X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V,E=X
    Ft,h0t=ts.nl(U,V,E)
    V1,E1=keep(V,E,lambda k:k[0]==0 or k==(1,1));F1,h01=ts.nl(U,V1,E1)
    V2,E2=keep(V,E,lambda k:k[0]==0 or k[0]==1);F2,h02=ts.nl(U,V2,E2)
    e0=nrm(h01-h0t)/nrm(h0t);e02=nrm(F1[(0,2)][0]-Ft[(0,2)][0])/nrm(Ft[(0,2)][0]);e04=nrm(F1[(0,4)][0]-Ft[(0,4)][0])/nrm(Ft[(0,4)][0])
    e0b=nrm(h02-h0t)/nrm(h0t);e02b=nrm(F2[(0,2)][0]-Ft[(0,2)][0])/nrm(Ft[(0,2)][0])
    print("%5d %.2e   %.3f          %.3f          %.3f        | %.3f  %.3f"%(t,abs(V[(1,1)][ys]),e0,e02,e04,e0b,e02b),flush=True)
