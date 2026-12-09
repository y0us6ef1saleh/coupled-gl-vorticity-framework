import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from e1diag import *
from red3d import Red
Re=float(sys.argv[1]);f=sys.argv[2];times=[int(x) for x in sys.argv[3].split(',')];tag=sys.argv[4]
R=pickle.load(open(f,'rb'));allm=list(R[0][2].keys())
streaks=[m for m in allm if m[0]==0];pert=[(1,1),(1,3),(1,5),(1,7)];harm=[(2,0),(2,2),(2,4)]
D=Diag(Re,allm,8);ts=D.ts;Dm=ts.D;W=ts.w;nb=65
red=Red(Re,pert+streaks,harm,64,8,0.05,100)
def eigvec(U,Vb,Eb):
    n=len(pert);dim=2*nb*n
    def f_(x):
        V={k:v.copy() for k,v in Vb.items()};E={k:v.copy() for k,v in Eb.items()}
        for i,m in enumerate(pert): V[m]=x[2*i*nb:(2*i+1)*nb].copy();E[m]=x[(2*i+1)*nb:(2*i+2)*nb].copy()
        r=D.rhs(U,V,E,pert);return np.concatenate([np.concatenate([r[m][0],r[m][1]]) for m in pert])
    J=np.zeros((dim,dim),complex);d=1e-8
    for j in range(dim):
        x=np.zeros(dim,complex);x[j]=d;J[:,j]=(f_(x)-f_(-x))/(2*d)
    lam,Vec=np.linalg.eig(J);ok=np.where((abs(lam.imag+0.185)<0.02)&(abs(lam.real)<0.05))[0]
    # pick the one with the largest (1,1) v content
    best=max(ok,key=lambda k:np.sqrt(W@abs(Vec[0:nb,k])**2)/np.linalg.norm(Vec[:,k]))
    x=Vec[:,best];Vs={m:x[2*i*nb:(2*i+1)*nb].copy() for i,m in enumerate(pert)};Es={m:x[(2*i+1)*nb:(2*i+2)*nb].copy() for i,m in enumerate(pert)}
    return lam[best],Vs,Es
def energy(V,E,m):
    n,mm=m;k2=(n*AL3)**2+(mm*BE3)**2;v=V[m];e=E[m];return 0.5/k2*(W@(abs(Dm@v)**2+k2*abs(v)**2)+W@abs(e)**2)
def beta(U,Vb,Eb,amps):
    lam,Vs,Es=eigvec(U,Vb,Eb);out=[]
    for a in amps:
        s=a/abs(Vs[(1,1)][ys]);V={m:np.zeros(nb,complex) for m in allm};E={m:np.zeros(nb,complex) for m in allm}
        for m in streaks: V[m]=Vb[m].copy();E[m]=Eb[m].copy()
        for m in pert: V[m]=s*Vs[m];E[m]=s*Es[m]
        g0=D.growth(U,V,E)
        red.Om=g0.imag;red.J=None;red.solve_slaved(U,V,E,True)
        g1=D.growth(U,V,E).real;E11=energy(V,E,(1,1))
        out.append((a,E11,lam.real,g0.real,g1,-(g1-g0.real)/E11,abs(V[(2,0)][ys])/a**2))
    return out
rows=[]
for t in times:
    X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V,E=X;dU=U-(1-ts.sol.y**2)
    for lamb in (0.0,0.5,1.0,1.5):
        for mu in (0.0,0.5,1.0,1.5):
            Ub=(1-ts.sol.y**2)+lamb*dU
            Vb={m:(mu*V[m] if m[0]==0 else np.zeros(nb,complex)) for m in allm};Eb={m:(mu*E[m] if m[0]==0 else np.zeros(nb,complex)) for m in allm}
            Vb={m:v for m,v in Vb.items() if m in streaks};Eb={m:v for m,v in Eb.items() if m in streaks}
            # pert zero entries needed by rhs
            for m in pert: Vb[m]=np.zeros(nb,complex);Eb[m]=np.zeros(nb,complex)
            res=beta(Ub,Vb,Eb,[1e-4,3e-4,1e-3])
            ensm=W@(Dm@(lamb*dU))**2;estr=sum(energy(Vb,Eb,m) for m in streaks if m[1]>0 and abs(mu)>0) if mu>0 else 0.0
            rows.append((t,lamb,mu,ensm,estr,res))
            print("t=%d lam=%.1f mu=%.1f ens_mean=%.2e Estr=%.2e | "%(t,lamb,mu,ensm,estr)+" | ".join("a=%.0e: beta_E=%.2f"%(r[0],r[5]) for r in res)+" | Re(eig)=%.2e"%res[0][2],flush=True)
pickle.dump(rows,open('betabase_%s.pkl'%tag,'wb'))
