import sys,time,pickle,numpy as np
from p3d import *
k=1.02056;th=np.pi/4;al=k*np.cos(th);be=k*np.sin(th)
name=sys.argv[1]
cfg={"full":([(1,1),(2,0),(2,2),(0,2)],False),"mean":([(1,1),(0,2)],False),"harm":([(1,1),(2,0),(2,2)],True),"meanU":([(1,1)],False),"streak":([(1,1),(0,2)],True)}[name]
As=[2e-6,3e-6,4.5e-6,6.5e-6,1e-5]
sol=P3(al,be,cfg[0],64,cfg[1],8);z=init(sol,As[0]);z=eta_fix(sol,z,As[0]);out=[]
t=time.time()
for a in As:
    z,nr=newton2(sol,z,a,it=14,tol=1e-16)
    d=sol.unpack(z)[5]-sol.Rce;out.append((a,d,nr));print(name,a,d,nr,time.time()-t,flush=True)
pickle.dump(out,open('r3d_%s.pkl'%name,'wb'))
