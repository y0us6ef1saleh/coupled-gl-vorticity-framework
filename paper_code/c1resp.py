import os,sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
Re=sys.argv[1];a0s=sys.argv[2];ref=sys.argv[3];tmax=float(sys.argv[4]);step=int(sys.argv[5])
sys.argv=['c1.py',Re,a0s,'0','1.0','10','ap']
src=open('c1.py').read().split("U,V,E,c=ts.init(a0)")[0]
if os.environ.get('CFG')=='30':
    src=src.replace("streaks=[(0,2),(0,4),(0,6),(0,8)];pert=[(1,1),(1,3),(1,5),(1,7)]","streaks=[(0,m) for m in (2,4,6,8,10,12)];pert=[(1,m) for m in (1,3,5,7,9,11)]")
exec(src)
from ts3d import AL3
R=pickle.load(open(ref,'rb'));Up=1-D.ts.sol.y**2
U0,V00,E00,c0=ts.init(float(a0s));tg=-AL3*c0.real;npt=len(pert)
def applyJ(U,Vs,Es,x):
    V={m:np.zeros(nb,complex) for m in allm};E={m:np.zeros(nb,complex) for m in allm}
    for m in streaks: V[m]=Vs[m];E[m]=Es[m]
    for i,m in enumerate(pert): V[m]=x[2*i*nb:(2*i+1)*nb].copy();E[m]=x[(2*i+1)*nb:(2*i+2)*nb].copy()
    r=D.rhs(U,V,E,pert);return np.concatenate([np.concatenate([r[m][0],r[m][1]]) for m in pert])
zV={m:np.zeros(nb,complex) for m in allm};dim=2*nb*npt
J0=np.zeros((dim,dim),complex)
for j in range(dim):
    x=np.zeros(dim,complex);x[j]=1e-8;J0[:,j]=(applyJ(Up,zV,zV,x)-applyJ(Up,zV,zV,-x))/2e-8
lam,Vec=np.linalg.eig(J0);ok=np.where((abs(lam.imag-tg)<0.02)&(abs(lam.real)<0.05))[0]
k=max(ok,key=lambda k:np.sqrt(W@abs(Vec[0:nb,k])**2)/np.linalg.norm(Vec[:,k]));l0=lam[k]
phi=Vec[:,k]/Vec[ys,k];psi=np.linalg.inv(Vec)[k]*Vec[ys,k]
A=l0*np.eye(dim)-J0+np.outer(phi,psi);Ai=np.linalg.inv(A)
print("lam0",l0,"psi.phi",psi@phi,flush=True)
def J1(U,Vs,Es,x): return applyJ(U,Vs,Es,x)-J0@x
rows=[]
for X in R:
    t,U,V0,E0=X
    if t>tmax or int(t)%step: continue
    Vs={m:(V0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm};Es={m:(E0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm}
    res={}
    for name,(UU,VV,EE) in (("full",(U,Vs,Es)),("U",(U,zV,zV)),("S",(Up,Vs,Es))):
        lex=eigvec(UU,VV,EE,tg)[0]-l0
        y1=J1(UU,VV,EE,phi);l1=psi@y1;w=y1-phi*l1;x=Ai@w;l2=psi@J1(UU,VV,EE,x)
        y2=J1(UU,VV,EE,x);  # third-order
        w2=y2-phi*(psi@y2);x2=Ai@w2;l3=psi@J1(UU,VV,EE,x2)-l1*(psi@(Ai@(Ai@w)*0+0)) if False else None
        res[name]=(lex.real,l1.real,l2.real)
    rows.append((t,res));print("%4d | full ex %+.2e  1st %+.2e  1+2 %+.2e | U ex %+.2e 1st %+.2e 1+2 %+.2e | S ex %+.2e 1st %+.2e 1+2 %+.2e"%((t,)+tuple(v for n in ("full","U","S") for v in (res[n][0],res[n][1],res[n][1]+res[n][2]))),flush=True)
pickle.dump(rows,open('resp_%s.pkl'%os.path.basename(ref),'wb'))
