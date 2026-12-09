import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from e1diag import *
Re=float(sys.argv[1]);f=sys.argv[2];times=[int(x) for x in sys.argv[3].split(',')]
R=pickle.load(open(f,'rb'));modes=list(R[0][2].keys());D=Diag(Re,modes,8)
def scaled(V,E,s):
    f=lambda k: s if k[0]==1 else (s*s if k[0]==2 else 1.0)
    return {k:v*f(k) for k,v in V.items()},{k:v*f(k) for k,v in E.items()}
print("t  |A|=|v11|  g(1)  g(0+)  gamma_s  gamma_0   lag=g(0+)-gs   nl=g(1)-g(0+)   beta_t=-nl/|A|^2")
out=[]
for t in times:
    X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V,E=X
    A=abs(V[(1,1)][ys]);g1=D.growth(U,V,E).real
    Vs,Es=scaled(V,E,1e-3);g0=D.growth(U,Vs,Es).real
    Vb={k:(v if k[0]==0 else 0*v) for k,v in V.items()};Eb={k:(v if k[0]==0 else 0*v) for k,v in E.items()}
    gim=D.growth(U,V,E).imag
    gs=D.eig(U,Vb,Eb,[(1,1),(1,3),(1,5),(1,7)],V[(1,1)],gim)[1].real
    zV={k:0*v for k,v in V.items()};zE={k:0*v for k,v in E.items()}
    g00=D.eig(U,zV,zE,[(1,1)],V[(1,1)],gim)[1].real
    dU=np.sqrt(w@(U-(1-y**2))**2)
    print(t,"%.2e  %+.3e %+.3e %+.3e %+.3e  %+.3e  %+.3e  %.3e"%(A,g1,g0,gs,g00,g0-gs,g1-g0,-(g1-g0)/A**2),flush=True)
    out.append((t,A,g1,g0,gs,g00,dU))
pickle.dump(out,open('e1scan_%s.pkl'%f.replace('.pkl',''),'wb'))
