import os,sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
Re=sys.argv[1];a0s=sys.argv[2];ref=sys.argv[3];tag=sys.argv[4];tmax=float(sys.argv[5]);step=int(sys.argv[6])
sys.argv=['c1.py',Re,a0s,'0','1.0','10','ap']
src=open('c1.py').read().split("U,V,E,c=ts.init(a0)")[0]
if os.environ.get('CFG')=='30':
    src=src.replace("streaks=[(0,2),(0,4),(0,6),(0,8)];pert=[(1,1),(1,3),(1,5),(1,7)]","streaks=[(0,m) for m in (2,4,6,8,10,12)];pert=[(1,m) for m in (1,3,5,7,9,11)]")
exec(src)
from ts3d import AL3,BE3
R=pickle.load(open(ref,'rb'));Up=1-D.ts.sol.y**2;Dm=D.ts.D
U0,V00,E00,c0=ts.init(float(a0s));tg=-AL3*c0.real
def energy(V,E,m):
    n,mm=m;k2=(n*AL3)**2+(mm*BE3)**2;v=V[m];e=E[m];return 0.5/k2*(W@(abs(Dm@v)**2+k2*abs(v)**2)+W@abs(e)**2)
zV={m:np.zeros(nb,complex) for m in allm}
l0=eigvec(Up,zV,zV,tg)[0].real;rows=[]
print("lam0 %.3e tgt %.4f"%(l0,tg))
for X in R:
    t,U,V0,E0=X
    if t>tmax or int(t)%step: continue
    V={m:V0[m].copy() for m in allm};E={m:E0[m].copy() for m in allm}
    lam,Vs_,Es_,_,_=eigvec(U,V,E,tg);lf=lam.real;lU=eigvec(U,zV,zV,tg)[0].real
    Vs={m:(V0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm};Es={m:(E0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm}
    lS=eigvec(Up,Vs,Es,tg)[0].real
    A=abs(V0[(1,1)][ys]);ph=V0[(1,1)][ys]/A
    for m in pert: V[m]=A*Vs_[m]*ph;E[m]=A*Es_[m]*ph
    red.Om=lam.imag;red.lu=None;red.solve_slaved(U,V,E,True);g1=D.growth(U,V,E).real;nl=g1-lf;E11=energy(V,E,(1,1))
    dU=U-Up;ens=W@(Dm@dU)**2;Est=sum(energy(Vs,Es,m) for m in allm if m[0]==0 and m[1]>0)
    rows.append((t,A,lf,lU,lS,l0,nl,E11,ens,Est))
    print("%4d A=%.2e | dlam: full %+.2e U %+.2e S %+.2e | nl %+.2e (beta=%.1f) | ens %.2e Estr %.2e"%(t,A,lf-l0,lU-l0,lS-l0,nl,-nl/E11,ens,Est),flush=True)
pickle.dump(rows,open('c1bud_%s.pkl'%tag,'wb'))
