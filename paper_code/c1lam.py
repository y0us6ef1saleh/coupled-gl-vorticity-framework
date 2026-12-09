import os,sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
sys.argv=['c1.py','9500','2e-4','0','1.0','10','ap']
src=open('c1.py').read().split("U,V,E,c=ts.init(a0)")[0]
exec(src)
from ts3d import AL3,BE3
R=pickle.load(open('tr_S45e.pkl','rb'));Up=1-D.ts.sol.y**2;Dm=D.ts.D
def energy(V,E,m):
    n,mm=m;k2=(n*AL3)**2+(mm*BE3)**2;v=V[m];e=E[m];return 0.5/k2*(W@(abs(Dm@v)**2+k2*abs(v)**2)+W@abs(e)**2)
zV={m:np.zeros(nb,complex) for m in allm}
rows=[];tg=-0.1855
for X in R:
    t,U,V0,E0=X
    if int(t)%20: continue
    V={m:V0[m].copy() for m in allm};E={m:E0[m].copy() for m in allm}
    lf=eigvec(U,V,E,tg)[0].real
    lU=eigvec(U,zV,zV,tg)[0].real
    Vs={m:(V0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm};Es={m:(E0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm}
    lS=eigvec(Up,Vs,Es,tg)[0].real
    l0=eigvec(Up,zV,zV,tg)[0].real
    dU=U-Up;ens=W@(Dm@dU)**2;Es_=sum(energy(Vs,Es,m) for m in allm if m[0]==0 and m[1]>0)
    A=abs(V0[(1,1)][ys]);rows.append((t,A,lf,lU,lS,l0,ens,Es_));print("%4d A=%.2e lam: full %+.3e U-only %+.3e S-only %+.3e base %+.3e | ens_mean %.2e Estr %.2e"%(t,A,lf,lU,lS,l0,ens,Es_),flush=True)
pickle.dump(rows,open('c1lam.pkl','wb'))
