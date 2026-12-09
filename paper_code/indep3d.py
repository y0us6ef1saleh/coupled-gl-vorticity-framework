# Phase 2: independent check of the nonlinear term and energy balance of the (v,eta) Galerkin stepper.
# Uses CONVECTIVE form (u.grad)u on its OWN padded grid, then projects to (v,eta); compares with ts3d's rotational form.
import numpy as np,sys,os,time
os.environ.setdefault('NZ','20')
import ts3d
from ts3d import TS,AL3,BE3
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);M=int(sys.argv[4])
modes=[(n,m) for n in range(3) for m in range(M+1) if (n,m)!=(0,0)]
ts=TS(Re,modes,N=int(os.environ.get("NN","64")),Nx=8);U,V,E,c=ts.init(a0);prev=None
for s_ in range(int(T/ts.dt)): U,prev=ts.step(U,V,E,prev)
D=ts.D;N=ts.N;nb=N+1;w=ts.w
NXi,NZi=12,40   # independent grid (different from solver's 8x20)
ms=ts.sol.modeset(V,E)
def build(ms,U):
    C={k:np.zeros((NXi,NZi,nb),complex) for k in 'uvw'}
    for (n,m),(kx,kz,v,e) in ms.items():
        k2=kx*kx+kz*kz;Dv=D@v;u=1j/k2*(kx*Dv-kz*e);ww=1j/k2*(kz*Dv+kx*e)
        for k,val in zip('uvw',(u,v,ww)):
            C[k][n%NXi,m%NZi]+=val
            if n>0: C[k][(-n)%NXi,(-m)%NZi]+=np.conj(val)
    return C
C=build(ms,U)
kxg=np.fft.fftfreq(NXi,1/NXi)*AL3;kzg=np.fft.fftfreq(NZi,1/NZi)*BE3
def phys(Ck): return np.fft.ifftn(Ck,axes=(0,1)).real*NXi*NZi
def ddx(Ck): return 1j*kxg[:,None,None]*Ck
def ddz(Ck): return 1j*kzg[None,:,None]*Ck
def ddy(Ck): return np.einsum('ij,xzj->xzi',D,Ck)
# divergence check
div=np.abs(ddx(C['u'])+ddy(C['v'])+ddz(C['w'])).max()
Ut=U[None,None,:]
uf=phys(C['u'])+Ut;vf=phys(C['v']);wf=phys(C['w'])
grads={}
Cm=dict(C);Cm['u']=C['u'].copy();Cm['u'][0,0]+=U
conv={}
for k in 'uvw':
    conv[k]=uf*phys(ddx(Cm[k]))+vf*phys(ddy(Cm[k]))+wf*phys(ddz(Cm[k]))
Fh={k:-np.fft.fftn(conv[k],axes=(0,1))/(NXi*NZi) for k in 'uvw'}  # F=-(u.grad)u
nlv,h0=ts.nl(U,V,E)
err=0;ref=0
for (n,m) in ts.modes:
    kx=n*AL3;kz=m*BE3;k2=kx*kx+kz*kz
    fx,fy,fz=[Fh[k][n%NXi,m%NZi] for k in 'uvw']
    a=-k2*fy-D@(1j*kx*fx+1j*kz*fz);b=1j*kz*fx-1j*kx*fz
    A,B=nlv[(n,m)]
    err=max(err,np.abs(a-A)[2:-2].max(),np.abs(b-B)[1:-1].max());ref=max(ref,np.abs(A).max(),np.abs(B).max())
h0c=Fh['u'][0,0].real
print("div max %.2e"%div)
print("nonlinear (v,eta) rotational vs convective: max err %.3e, max |N| %.3e, rel %.2e"%(err,ref,err/ref))
print("mean-flow forcing: max |h0-h0conv| %.3e (max|h0| %.3e)"%(np.abs(h0-h0c).max(),np.abs(h0).max()))
# energy transfer test: <u'.(u'.grad)u'> must vanish for the retained set (perturbation only)
Cp=C;up=phys(Cp['u']);vp=phys(Cp['v']);wp=phys(Cp['w'])
tr=0
for k,fld in zip('uvw',(up,vp,wp)):
    cc=up*phys(ddx(Cp[k]))+vp*phys(ddy(Cp[k]))+wp*phys(ddz(Cp[k]))
    tr+=np.einsum('xzj,xzj,j->',fld,cc,w)/(NXi*NZi)
E2=0
for fld in (up,vp,wp): E2+=np.einsum('xzj,xzj,j->',fld,fld,w)/(NXi*NZi)
print("nonlinear energy transfer %.3e relative to ||u'||^2-weighted scale %.3e"%(tr,E2*np.abs(ts.sol.al)))
