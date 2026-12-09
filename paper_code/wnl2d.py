# Independent check: locked-amplitude 2D travelling wave (psi formulation, Newton), plane Poiseuille flow, fixed flux.
import numpy as np,sys
from scipy.optimize import root
from pp import cheb,os_eig
Re=5772.22;K=1.02056;N=64;nu=1/Re
D,y=cheb(N);D2=D@D;D3=D2@D;D4=D2@D2;I=np.eye(N+1)
th=np.pi*np.arange(N+1)/N;w=np.zeros(N+1);v_=np.ones(N-1);w[0]=w[N]=1/(N**2-1)
for k in range(1,N//2): v_-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
v_-=np.cos(N*th[1:-1])/(N**2-1);w[1:-1]=2*v_/N
Nx=8;xg=2*np.pi*np.arange(Nx)/(Nx*K);UP=1-y**2;j0=N//2
rows=np.arange(2,N-1)      # interior rows for 4th-order eq
def pack(p1,p2,s):return np.concatenate([p1.real,p1.imag,p2.real,p2.imag,[s.real,s.imag]])
def unpack(z):
    n=N+1;return z[:n]+1j*z[n:2*n],z[2*n:3*n]+1j*z[3*n:4*n],z[4*n]+1j*z[4*n+1]
Mm=np.zeros((N+2,N+2));
Mm[:N-1,:N+1]=nu*D2[1:N];Mm[:N-1,N+1]=-1.0;Mm[N-1,0]=1;Mm[N,N]=1;Mm[N+1,:N+1]=w
Mi=np.linalg.inv(Mm)
import os
if os.environ.get('FIXP')=='1':
    Mp=np.zeros((N+2,N+2));Mp[:N-1,:N+1]=nu*D2[1:N];Mp[N-1,0]=1;Mp[N,N]=1;Mp[N+1,N+1]=1  # g=0 (fixed pressure gradient)
    Mi=np.linalg.inv(Mp)
def fields(p1,p2):
    # perturbation psi on x-grid and derivatives
    def f(Dy):
        out=np.zeros((Nx,N+1))
        for n,p in ((1,p1),(2,p2)):
            out+=2*np.real(np.exp(1j*n*K*xg)[:,None]*(Dy@p)[None,:])
        return out
    return f
def ddx(p1,p2,Dy,order):
    out=np.zeros((Nx,N+1))
    for n,p in ((1,p1),(2,p2)):
        out+=2*np.real(((1j*n*K)**order)*np.exp(1j*n*K*xg)[:,None]*(Dy@p)[None,:])
    return out
def lap_c(p,n):return (D2-(n*K)**2*I)@p
def mean_flow(p1,p2):
    psi_y=ddx(p1,p2,D,0);psi_x=ddx(p1,p2,I,1);uv=np.mean(psi_y*(-psi_x),axis=0)
    rhs=np.zeros(N+2);rhs[:N-1]=(D@uv)[1:N];sol=Mi@rhs;return sol[:N+1]
def residual(z,A):
    p1,p2,s=unpack(z);U2=mean_flow(p1,p2);U=UP+U2;Upp=-2+D2@U2
    # nonlinear term J = psi_y lap psi_x - psi_x lap psi_y on grid (perturbation only)
    lap=lambda Dy_:None
    def L(p,n):return lap_c(p,n)
    py=ddx(p1,p2,D,0);px=ddx(p1,p2,I,1)
    # lap psi = sum (D2 - n^2K^2) p e^{inkx}; its x and y derivatives
    def lf(order_x,Dy):
        out=np.zeros((Nx,N+1))
        for n,p in ((1,p1),(2,p2)):
            out+=2*np.real(((1j*n*K)**order_x)*np.exp(1j*n*K*xg)[:,None]*(Dy@L(p,n))[None,:])
        return out
    J=py*lf(1,I)-px*lf(0,D)
    Jh=np.fft.fft(J,axis=0)/Nx   # coefficient of e^{i n K x}: index n
    res=[]
    for n,p in ((1,p1),(2,p2)):
        sn=n*s;Lp=L(p,n)
        r=(sn+1j*n*K*U)*Lp-1j*n*K*Upp*p-nu*(D2-(n*K)**2*I)@Lp+Jh[n]
        R=np.zeros(N+1,complex);R[2:N-1]=r[2:N-1]
        R[0]=p[0];R[1]=(D@p)[0];R[N-1]=(D@p)[N];R[N]=p[N]
        res.append(R)
    c1=np.array([ (p1[j0]*K).real-A, p1[j0].imag ])   # |v1(0)|=A, gauge Im psi1(0)=0
    # replace two rows: use normalisation instead of two interior eq rows of mode 1 (rows j0 and j0+1 imag/real)
    return res,c1
def F(z,A):
    res,c1=residual(z,A);R1,R2=res
    out=np.concatenate([R1.real,R1.imag,R2.real,R2.imag])
    # unknown count has 2 extra (s): replace R1 real&imag at an interior row far from walls by normalisation conds
    return np.concatenate([out,c1])
def solve(A,Re_=Re):
    c,v,_,_=os_eig(Re_,K,N);p1=1j*v/K;p1=p1/p1[j0]*(A/K);s=-1j*K*c;p2=np.zeros(N+1,complex)
    z=pack(p1,p2,s);sol=root(F,z,args=(A,),method='lm',tol=1e-14,options={'xtol':1e-14,'ftol':1e-14,'maxiter':4000})
    return sol
if __name__=="__main__":
    c,v,_,_=os_eig(Re,K,N);print('linear sigma',(-1j*K*c).real)
    for A in [float(a) for a in sys.argv[1:]]:
        sol=solve(A);p1,p2,s=unpack(sol.x);print('A=%g success=%s |F|=%.2e sigma=%.6e sigma/A^2=%.4f  omega=%.6f'%(A,sol.success,np.abs(sol.fun).max(),s.real,s.real/A**2,-s.imag),flush=True)
