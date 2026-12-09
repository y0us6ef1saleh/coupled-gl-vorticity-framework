import numpy as np,pickle,sys,time,os
FILT=float(os.environ.get('FILT','0'))
from p3d import P3
from pp import os_eig
K0=1.02056;TH=np.deg2rad(float(os.environ.get("TH_DEG","45")));AL3=K0*np.cos(TH);BE3=K0*np.sin(TH)
class TS:
    def __init__(s,Re,modes,N=64,Nx=8,dt=0.05):
        s.nmax=max(m[0] for m in modes);s.mmax=max(m[1] for m in modes);s.Re=Re;s.dt=dt;s.sol=P3(AL3,BE3,modes,N,False,Nx);sol=s.sol;s.N=N;s.D=sol.D;s.D2=sol.D2;s.I=sol.I;s.w=sol.w
        s.modes=sol.modes;s.ys=sol.ystar;D2=s.D2;I=s.I
        s.M={}
        for (n,m) in s.modes:
            k2=(n*AL3)**2+(m*BE3)**2;L=D2-k2*I;L2=L@L
            A=(L-dt/2*L2/Re).astype(complex);B=(L+dt/2*L2/Re)
            A[0]=0;A[0,0]=1;A[N]=0;A[N,N]=1;A[1]=s.D[0];A[N-1]=s.D[N]
            Ae=(I-dt/2*L/Re).astype(complex);Be=(I+dt/2*L/Re);Ae[0]=0;Ae[0,0]=1;Ae[N]=0;Ae[N,N]=1
            s.M[(n,m)]=(np.linalg.inv(A),B,np.linalg.inv(Ae),Be,k2,L)
        Mu=I-dt/2*D2/Re;Mu=Mu.copy();Mu[0]=0;Mu[0,0]=1;Mu[N]=0;Mu[N,N]=1;s.Mui=np.linalg.inv(Mu);s.Bu=I+dt/2*D2/Re
        one=np.ones(N+1);one[0]=0;one[N]=0;s.Ubv=s.Mui@one
    def nl(s,U,V,E):
        ms=s.sol.modeset(V,E);H=s.sol.residual_core(U,ms,0,s.Re,0);Nx=s.sol.Nx;Nz=s.sol.Nz;out={}
        for (n,m) in s.modes:
            hx,hy,hz=[Hh[n%Nx,m%Nz] for Hh in H];kx=n*AL3;kz=m*BE3;k2=kx*kx+kz*kz
            out[(n,m)]=(-k2*hy-s.D@(1j*kx*hx+1j*kz*hz),1j*kz*hx-1j*kx*hz)
        return out,H[0][0,0].real
    def step(s,U,V,E,prev):
        nlv,h0=s.nl(U,V,E);dt=s.dt
        if prev is None: prev=(nlv,h0)
        for (n,m) in s.modes:
            Ai,B,Aei,Be,k2,L=s.M[(n,m)];a,b=nlv[(n,m)];pa,pb=prev[0][(n,m)]
            r=B@V[(n,m)]+dt*(1.5*a-0.5*pa);r[[0,1,s.N-1,s.N]]=0;V[(n,m)]=Ai@r
            if m>0:
                r=Be@E[(n,m)]+dt*(1.5*b-0.5*pb);r[[0,s.N]]=0;E[(n,m)]=Aei@r
            if FILT>0:
                f=np.exp(-FILT*(max(n/s.nmax,m/s.mmax))**8*dt);V[(n,m)]*=f;E[(n,m)]*=f
            if n==0: V[(n,m)]=V[(n,m)].real+0j;E[(n,m)]=1j*E[(n,m)].imag
        r=s.Bu@U+dt*(1.5*h0-0.5*prev[1]);r[0]=0;r[s.N]=0;Ua=s.Mui@r
        G=(4/3-s.w@Ua)/(s.w@s.Ubv);U=Ua+G*s.Ubv
        return U,(nlv,h0)
    def init(s,a0):
        N=s.N;sol=s.sol;c,v,_,_=os_eig(sol.Rce*0+s.Re*np.cos(TH),K0,N);v=v/v[s.ys]*a0
        U=1-sol.y**2;V={m:np.zeros(N+1,complex) for m in s.modes};E={m:np.zeros(N+1,complex) for m in s.modes};V[(1,1)]=v.astype(complex);return U,V,E,c
if __name__=="__main__":
    Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);modes=eval(sys.argv[4])
    ts=TS(Re,modes);U,V,E,c=ts.init(a0);prev=None;t0=time.time();dt=ts.dt
    for s_ in range(int(T/dt)):
        U,prev=ts.step(U,V,E,prev)
        if s_%int(50/dt)==0: print(int(s_*dt),"|v11(y*)| %.4e"%abs(V[(1,1)][ts.ys]),"streak(0,2) %.2e"%(abs(V[(0,2)][ts.ys]) if (0,2) in V else 0),"max|dU| %.2e"%np.abs(U-(1-ts.sol.y**2)).max(),"%.0fs"%(time.time()-t0),flush=True)
