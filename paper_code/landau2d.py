# Independent-of-oblique-test: 2D finite-amplitude growth rate at fixed amplitude (Landau coefficient) at critical Re.
import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
A=float(sys.argv[1]);dt=float(sys.argv[2]);T=float(sys.argv[3]);tag=sys.argv[4];Re=5772.22
modes=[(1,0),(2,0),(3,0),(4,0)]
import os
ts=TS(Re,modes,64,16,dt)
if os.environ.get('FIXP')=='1':
    def step_p(U,V,E,prev,ts=ts):
        nlv,h0=ts.nl(U,V,E);dt=ts.dt
        if prev is None: prev=(nlv,h0)
        for (n,m) in ts.modes:
            Ai,B,Aei,Be,k2,L=ts.M[(n,m)];a,b=nlv[(n,m)];pa,pb=prev[0][(n,m)]
            r=B@V[(n,m)]+dt*(1.5*a-0.5*pa);r[[0,1,ts.N-1,ts.N]]=0;V[(n,m)]=Ai@r
        r=ts.Bu@U+dt*(1.5*h0-0.5*prev[1])+dt*(2/ts.Re)*np.ones(ts.N+1);r[0]=0;r[ts.N]=0;Ua=ts.Mui@r
        return Ua,(nlv,h0)
    ts.step=step_p;N=ts.N;j0=N//2
c,v,_,_=os_eig(Re,K0,N);v=v/v[j0]*A
U=1-ts.sol.y**2;V={m:np.zeros(N+1,complex) for m in ts.modes};E={m:np.zeros(N+1,complex) for m in ts.modes};V[(1,0)]=v.astype(complex)
prev=None;acc=0;nacc=0;rec=[];ev=int(round(100/dt));t0=time.time()
for k in range(int(round(T/dt))):
    U,prev=ts.step(U,V,E,prev)
    a=abs(V[(1,0)][j0]);acc+=np.log(a/A);nacc+=1;V[(1,0)]=V[(1,0)]*(A/a)
    if (k+1)%ev==0:
        g=acc/(nacc*dt);acc=0;nacc=0
        rec.append(((k+1)*dt,g,g/A**2,np.sqrt(ts.w@(U-(1-ts.sol.y**2))**2),abs(V[(2,0)][j0])))
        print("t=%6.0f g=%.5e g/A^2=%.4f |dU|=%.3e |v20(0)|=%.3e  %.0fs"%(rec[-1]+(time.time()-t0,)),flush=True)
        pickle.dump(rec,open('landau_%s.pkl'%tag,'wb'))
