import os,sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
sys.argv=['c1.py','9500','2e-4','0','1.0','10','ap']
src=open('c1.py').read().split("U,V,E,c=ts.init(a0)")[0];exec(src)
R=pickle.load(open('tr_S45e.pkl','rb'));byt={int(r[0]):r for r in R};Up=1-D.ts.sol.y**2
zV={m:np.zeros(nb,complex) for m in allm};tg=-0.1855
l0=eigvec(Up,zV,zV,tg)[0].real
print("t family eps: dlam/eps   (eps=1 is the true state; constant => linear response holds)")
for t in (100,200,300,400,500,600,800):
    _,U,V0,E0=byt[t];dU=U-Up
    Vs={m:(V0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm};Es={m:(E0[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm}
    rU=[];rS=[]
    for eps in (0.1,0.3,0.6,1.0):
        rU.append((eigvec(Up+eps*dU,zV,zV,tg)[0].real-l0)/eps)
        rS.append((eigvec(Up,{m:eps*v for m,v in Vs.items()},{m:eps*v for m,v in Es.items()},tg)[0].real-l0)/eps)
    print(t,"U:",np.array2string(np.array(rU),precision=2,formatter={'float':lambda x:"%+.2e"%x}),"| S:",np.array2string(np.array(rS),precision=2,formatter={'float':lambda x:"%+.2e"%x}),flush=True)
