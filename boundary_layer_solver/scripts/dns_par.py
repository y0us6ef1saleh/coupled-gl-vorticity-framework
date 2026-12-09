"""2-D spatial DNS about a PARALLEL Blasius flow (base maintained by forcing): disturbance stream function psi, Fourier in x (with fringe), Chebyshev in y,
CN (linear, incl. base advection) + AB2 (nonlinear), wall vorticity source at frequency omega.  Independent reference for the parallel NPSE march.
   lap(psi)_t = -U lap(psi)_x + U'' psi_x - [psi_y lap(psi)_x - psi_x lap(psi)_y] + lap^2 psi/Re + f - lambda(x) lap(psi)"""
import sys,pickle,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import profiles as P, Grid
Re=float(sys.argv[1]);F=86e-6;om=F*Re;amp=float(sys.argv[2]);tag=sys.argv[3];Tend=float(sys.argv[4]);Nx=int(sys.argv[5]) if len(sys.argv)>5 else 1024
Lx=1100.;fr0=900.;xf=60.;ny=int(sys.argv[6]) if len(sys.argv)>6 else 96
prof=P.blasius(ymax=40);g=Grid(ny-1,0,40,stretch=10);D=g.D;D2=D@D;y=g.y;n=g.nb;U,U1,U2=prof(y);I=np.eye(n)
x=np.arange(Nx)*Lx/Nx;kx=2*np.pi*np.fft.rfftfreq(Nx,Lx/Nx);nk=kx.size
T=2*np.pi/om;nper=int(sys.argv[7]) if len(sys.argv)>7 else 256;dt=T/nper;nsteps=int(Tend/dt)
lam=np.where(x>fr0,0.15*np.sin(0.5*np.pi*np.minimum(1,(x-fr0)/(0.5*(Lx-fr0))))**2+0.15*(x>fr0+0.5*(Lx-fr0))*0,0.0)     # fringe strength
lam=0.3*np.clip((x-fr0)/80,0,1)**2*(x>fr0)
G=np.exp(-((x-xf)/8)**2);H=np.exp(-(y/2)**2);S0=np.outer(G,H)                                              # source shape (Nx,n)
Shat=np.fft.rfft(S0,axis=0)
def bcrows(M,k):
    M=M.copy();M[0]=0;M[0,0]=1;M[1]=D[0];M[n-2]=D[n-1];M[n-1]=0
    if k==0: M[n-1]=D2[n-1]
    else: M[n-1,n-1]=1
    return M
Lk=[];Ak=[];Minv=[];RL=[];RA=[]
for j,k in enumerate(kx):
    L=D2-k*k*I;A=-1j*k*np.diag(U)@L+1j*k*np.diag(U2)+L@L/Re
    Mm=bcrows(L-0.5*dt*A,k);Minv.append(np.linalg.inv(Mm));RL.append(L.astype(complex));RA.append((0.5*dt*A).astype(complex))
Minv=np.array(Minv);RL=np.array(RL);RA=np.array(RA)
bcmask=np.zeros(n,bool);bcmask[[0,1,n-2,n-1]]=True
dealias=(kx<=(2/3)*kx.max()).astype(float)
def nonlin(psih):
    u=np.einsum('ij,kj->ki',D,psih) if False else psih@D.T                     # u hat (nk,n)
    v=-1j*kx[:,None]*psih
    Z=np.array([ (D2-k*k*I)@p for k,p in zip(kx,psih)]) if False else psih@D2.T-(kx**2)[:,None]*psih
    Zx=1j*kx[:,None]*Z;Zy=Z@D.T
    ph=lambda a:np.fft.irfft(a*dealias[:,None],n=Nx,axis=0)
    N=ph(u)*ph(Zx)+ph(v)*ph(Zy)
    return np.fft.rfft(N,axis=0)*dealias[:,None],ph(Z)
psih=np.zeros((nk,n),complex);Nold=np.zeros((nk,n),complex);t=0.0
# accumulators over the last nacc periods
nacc=4;tacc=Tend-nacc*T;acc={h:np.zeros((Nx,n),complex) for h in (1,2,3)};accm=np.zeros((Nx,n));cnt=0;t0=time.time()
for s in range(nsteps):
    Nh,Zp=nonlin(psih)
    fz=amp*np.cos(om*(t+0.5*dt))*Shat
    Nex=1.5*Nh-0.5*Nold if s>0 else Nh;Nold=Nh
    lamZ=np.fft.rfft(lam[:,None]*Zp,axis=0)*dealias[:,None]
    rhs=np.einsum('kij,kj->ki',RL+RA,psih)+dt*(-Nex+fz-lamZ)
    rhs[:,bcmask]=0
    psih=np.einsum('kij,kj->ki',Minv,rhs);t+=dt
    if t>=tacc:
        uphys=np.fft.irfft(psih@D.T*dealias[:,None],n=Nx,axis=0)
        for h in (1,2,3): acc[h]+=uphys*np.exp(1j*h*om*t)
        accm+=uphys;cnt+=1
    if s%3000==0: print('t=%7.1f |u|max=%.3e  [%.0fs]'%(t,np.abs(psih@D.T).max()*0+np.fft.irfft(psih@D.T,n=Nx,axis=0).__abs__().max(),time.time()-t0),flush=True)
res={h:acc[h]/cnt for h in acc};res['mean']=accm/cnt
pickle.dump(dict(x=x,y=y,res=res,om=om,Re=Re,amp=amp),open('dns_%s.pkl'%tag,'wb'));print('done')
