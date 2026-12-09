import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from e1diag import *
Re=float(sys.argv[1]);f=sys.argv[2];step=int(sys.argv[3]);tag=sys.argv[4]
R=pickle.load(open(f,'rb'));modes=list(R[0][2].keys());D=Diag(Re,modes,8);ts=D.ts
Dm=ts.D;W=ts.w
def scaled(V,E,s):
    ff=lambda k: s if k[0]==1 else (s*s if k[0]==2 else 1.0)
    return {k:v*ff(k) for k,v in V.items()},{k:v*ff(k) for k,v in E.items()}
def energy(V,E,m):
    n,mm=m;k2=(n*AL3)**2+(mm*BE3)**2;v=V[m];e=E[m]
    return 0.5/k2*(W@(abs(Dm@v)**2+k2*abs(v)**2)+W@abs(e)**2)
rows=[]
for X in R[step-1::step]:
    t,U,V,E=X
    A=abs(V[(1,1)][ys]);g1=D.growth(U,V,E).real
    Vs,Es=scaled(V,E,1e-3);g0=D.growth(U,Vs,Es).real
    E11=energy(V,E,(1,1))
    dUy=Dm@(U-(1-y**2))                       # mean vorticity deviation
    ens_mean=W@dUy**2
    ens_streak=sum(W@abs(Dm@V[(0,m)])**2+ (m*BE3)**2*(W@abs(V[(0,m)])**2) for m in (2,4,6,8) if (0,m) in V)  # streak (v-based) vorticity-like measure
    ens_streak_eta=sum(W@abs(E[(0,m)])**2 for m in (2,4,6,8) if (0,m) in E)
    k2=AL3**2+BE3**2;W2=E11*2*k2  # wave enstrophy proxy ~ k2*E (|omega'|^2 ~ k^2 |u'|^2 order)
    rows.append((t,A,E11,g1,g0,g1-g0,ens_mean,ens_streak,ens_streak_eta))
rows=np.array(rows);pickle.dump(rows,open('e1reg_%s.pkl'%tag,'wb'))
print(tag,len(rows),"rows saved; cols t,A,E11,g1,g0,nl,ens_mean,ens_streak_v,ens_streak_eta")
