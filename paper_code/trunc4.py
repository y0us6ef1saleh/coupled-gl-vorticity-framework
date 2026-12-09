import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);tag=sys.argv[4];modes=eval(sys.argv[5]);Nx=int(sys.argv[6])
ts=TS(Re,modes,64,Nx,0.05);U,V,E,c=ts.init(a0)
from e1diag import Diag
from ts3d import AL3
D=Diag(Re,modes,Nx);nb=65;z={m:np.zeros(nb,complex) for m in modes}
def f_(x):
    Vv={k:v.copy() for k,v in z.items()};Ee={k:v.copy() for k,v in z.items()};Vv[(1,1)]=x[:nb];Ee[(1,1)]=x[nb:];r=D.rhs(U,Vv,Ee,[(1,1)])[(1,1)];return np.concatenate(r)
J=np.zeros((2*nb,2*nb),complex)
for j in range(2*nb):
    x=np.zeros(2*nb,complex);x[j]=1e-8;J[:,j]=(f_(x)-f_(-x))/2e-8
lam,Vec=np.linalg.eig(J);tg=-AL3*c.real;ok=np.where((abs(lam.imag-tg)<0.02)&(abs(lam.real)<0.05))[0];k=max(ok,key=lambda k:np.sqrt(ts.w@abs(Vec[:nb,k])**2)/np.linalg.norm(Vec[:,k]))
x=Vec[:,k]/Vec[ts.ys,k]*a0;V[(1,1)]=x[:nb].copy();E[(1,1)]=x[nb:].copy();print('IC eig',lam[k],flush=True)
prev=None;rec=[];t0=time.time();every=200
for s_ in range(int(T/0.05)):
    U,prev=ts.step(U,V,E,prev)
    if (s_+1)%every==0:
        rec.append(((s_+1)*0.05,U.copy(),{k:v.copy() for k,v in V.items()},{k:v.copy() for k,v in E.items()}))
        if len(rec)%10==0: pickle.dump(rec,open('tr_%s.pkl'%tag,'wb'));print('t=%.0f %.0fs'%((s_+1)*0.05,time.time()-t0),flush=True)
        if abs(U-(1-ts.sol.y**2)).max()>0.6 or not np.isfinite(U).all(): break
pickle.dump(rec,open('tr_%s.pkl'%tag,'wb'));print("saved",tag,len(rec),"%.0fs"%(time.time()-t0))
