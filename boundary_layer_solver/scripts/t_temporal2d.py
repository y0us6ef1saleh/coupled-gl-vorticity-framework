"""Temporal 2-D TS wave (Galerkin v-eta solver, modes (1,0),(2,0),(3,0), mean-flow distortion evolving in time) at fixed Re, alpha.
Records max|u1|, growth rate, mean-flow distortion, and the eigenvalue shift produced by U+dU."""
import sys,pickle,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import profiles as P, Solver, linear as Lin
from blsolver.profiles import Profile
Re=float(sys.argv[1]);alpha=float(sys.argv[2]);a0=float(sys.argv[3]);T=float(sys.argv[4]);tag=sys.argv[5]
prof=P.blasius(ymax=40)
sol=Solver(prof,Re,alpha,0.0,[(1,0),(2,0),(3,0)],N=120,y1=40,dt=0.05,stretch=10.0);g=sol.grid;D=g.D
lam,v,e=Lin.eigenvector_v_eta(g,prof,Re,alpha,0.0);c=-lam.imag/alpha
print('Re %g alpha %g: linear lambda %.6f%+.6fj  c=%.4f  sigma=%.5f'%(Re,alpha,lam.real,lam.imag,c,lam.real),flush=True)
u1=1j*(D@v)/alpha;v=v*a0/abs(u1).max()
dU=np.zeros(sol.nb);V={m:np.zeros(sol.nb,complex) for m in sol.modes};E={m:np.zeros(sol.nb,complex) for m in sol.modes};V[(1,0)]=v.astype(complex)
def umax(V): return abs(1j*(D@V[(1,0)])/alpha).max()
def shift(dU,guess):
    U0,U1,U2=prof(g.y);Ut=U0+dU;Pr=Profile('m',prof.y0,prof.y1,lambda y:Ut,lambda y:D@Ut,lambda y:D@(D@Ut),False,'delta*')
    w,vr=Lin.modes(g,Pr,Re,alpha,0.0,True);k=np.argmin(abs(w-guess));return w[k]
prev=None;rec=[];t0=time.time();dt=sol.dt;every=int(round(10/dt))
for s in range(int(round(T/dt))):
    dU,prev=sol.step(dU,V,E,prev)
    if (s+1)%every==0:
        rec.append(((s+1)*dt,umax(V),dU.copy(),{k:x.copy() for k,x in V.items()}))
        if len(rec)%10==0: print('t=%6.0f umax=%.4e max|dU|=%.3e [%.0fs]'%((s+1)*dt,rec[-1][1],abs(dU).max(),time.time()-t0),flush=True)
        if not np.isfinite(dU).all() or abs(dU).max()>0.3: print('stop');break
t=np.array([r[0] for r in rec]);A=np.array([r[1] for r in rec]);sig=np.gradient(np.log(A),t)
print('t   umax   sigma_eff  sigma_lin  | mean-flow shift (Re dlam from U+dU) | rest (eff-lin-meanflow) | max dU  | dU/A^2 max')
rows=[]
gl=lam
for i in range(len(t)):
    l2=shift(rec[i][2],gl);gl=l2
    if i>=9 and (i%max(1,len(t)//12)==0):
        dm=(l2-lam).real;ma=abs(rec[i][2]).max()
        print('%5.0f %.3e %+.4e %+.4e | %+.3e | %+.3e | %.2e | %.3f'%(t[i],A[i],sig[i],lam.real,dm,sig[i]-lam.real-dm,ma,ma/A[i]**2));rows.append((t[i],A[i],sig[i],dm,ma))
pickle.dump(dict(t=t,A=A,sig=sig,rec=rec,lam=lam,c=c,rows=rows),open('temporal2d_%s.pkl'%tag,'wb'))
