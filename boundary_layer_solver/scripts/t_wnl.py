"""Independent weakly-nonlinear (order A^3) shift of a 2-D TS wave in parallel Blasius flow, stream-function (Orr-Sommerfeld) form,
solvability with the discrete adjoint; SPATIAL (omega real, alpha complex) or TEMPORAL (alpha real, Omega complex); contributions: harmonic (2,0) and mean flow.
Used to check NPSE (spatial) and the Galerkin solver (temporal) independently."""
import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline
from blsolver import profiles as P, spatial, linear as Lin, Grid
prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10);D=g.D;D2=D@D;y=g.y;n=g.nb;I=np.eye(n);U,U1,U2=prof(y)
def Pmat(Re,Om,k):
    L=D2-k*k*I;M=1j*(k*np.diag(U)-Om*I)@L-1j*k*np.diag(U2)-L@L/Re
    M=M.astype(complex);M[0]=0;M[0,0]=1;M[1]=D[0];M[n-2]=0;M[n-2]=D[n-1];M[n-1]=0;M[n-1,n-1]=1   # psi(0)=psi'(0)=0 ; psi(Y)=psi'(Y)=0
    return M
def nullv(M):
    Uu,S,Vh=np.linalg.svd(M);return Vh[-1].conj(),Uu[:,-1],S[-1]
def comp(psi,kap): return dict(psi=psi,k=kap,u=D@psi,Z=(D2-kap**2*I)@psi)
def Nl(a,b): return a['u']*(1j*b['k']*b['Z'])-(1j*a['k']*a['psi'])*(D@b['Z'])           # u_a * dx(Z_b) - psi_a,x * dy(Z_b)
def conjc(c): return comp(np.conj(c['psi']),-np.conj(c['k']))
def run(Re,F,A,spatial_mode_flag):
    om=F*Re
    if spatial_mode_flag:
        al=spatial.spatial_mode(g,prof,Re,om,0.0,om/0.4+0j);Om1=om+0j;k1=al
        wrap=lambda a,Om:Pmat(Re,Om,a)
    else:
        alpha=float(sys.argv[4]);lam,_,_=Lin.eigenvector_v_eta(g,prof,Re,alpha,0.0);Om1=1j*lam;k1=alpha+0j
    # fundamental
    P1=Pmat(Re,Om1,k1);psi1,wl,s=nullv(P1);psi1=psi1/abs(D@psi1).max()*A;f1=comp(psi1,k1)
    # derivative of P wrt the unknown (alpha for spatial, Omega for temporal)
    h=1e-6
    dP=((Pmat(Re,Om1,k1+h)-Pmat(Re,Om1,k1-h))/(2*h) if spatial_mode_flag else (Pmat(Re,Om1+h,k1)-Pmat(Re,Om1-h,k1))/(2*h))
    den=wl.conj()@(dP@psi1)
    f1c=conjc(f1)
    # second harmonic: P(2Om,2k) psi2 = -Nl(1,1)
    N2=Nl(f1,f1);N2[[0,1,n-2,n-1]]=0;psi2=np.linalg.solve(Pmat(Re,2*Om1,2*k1),-N2);f2=comp(psi2,2*k1);f2c=conjc(f2)
    # mean flow
    Nm=Nl(f1,f1c)+Nl(f1c,f1)                       # vorticity-form forcing of the mean (not used directly)
    uv=np.real(f1['u']*np.conj(-1j*f1['k']*f1['psi']))   # placeholder (see below)
    # u-momentum forcing of the mean (primitive):  d<uv>/dy + d<u^2>/dx  with the same factors (u=psi_y, v=-psi_x)
    u=f1['u'];v=-1j*k1*psi1
    uvbar=(u*np.conj(v)+np.conj(u)*v)                # <u v> = sum over the pair (1,1*)  (real by construction for real k) 
    uubar=u*np.conj(u)*2
    if spatial_mode_flag:
        ai=k1.imag
        Fu=D@(uvbar.real)+(-2*ai)*uubar.real          # d/dx of e^{-2 Phi} gives -2 alpha_i
        Us=CubicSpline(y,U);Uys=CubicSpline(y,U1);Fs=CubicSpline(y,Fu)
        f=lambda t,Z:np.vstack([Z[1],Re*(-2*ai*Us(t)*Z[0]+Z[2]*Uys(t)+Fs(t)),2*ai*Z[0]])
        bc=lambda a,b:np.array([a[0],a[2],b[0]]);t=np.concatenate([np.linspace(0,10,400),np.linspace(10,y.max(),400)[1:]])
        sol=solve_bvp(f,bc,t,np.zeros((3,t.size)),tol=1e-10,max_nodes=200000);gm=sol.sol(y)[0];k0=2j*ai
    else:
        sg=Om1.imag;Fu=D@(uvbar.real)
        Fs=CubicSpline(y,Fu);f=lambda t,Z:np.vstack([Z[1],Re*(2*sg*Z[0]+Fs(t)),0*Z[0]])
        bc=lambda a,b:np.array([a[0],b[0],a[2]]);t=np.concatenate([np.linspace(0,10,400),np.linspace(10,y.max(),400)[1:]])
        sol=solve_bvp(f,bc,t,np.zeros((3,t.size)),tol=1e-10,max_nodes=200000);gm=sol.sol(y)[0];k0=0j
    Dm=D.copy();Dm[0]=0;Dm[0,0]=1;rhs=gm.copy();rhs[0]=0;psi0=np.linalg.solve(Dm,rhs);f0=comp(psi0.astype(complex),k0)
    # cubic forcing of the fundamental (stripped of exponentials): pairs giving wavenumber ~k1
    N_h=Nl(f1c,f2)+Nl(f2,f1c)       # harmonic * conj(fundamental)
    N_m=Nl(f0,f1)+Nl(f1,f0)         # mean * fundamental
    out={}
    for name,Nn in (('harmonic',N_h),('mean',N_m),('both',N_h+N_m)):
        Nn=Nn.copy();Nn[[0,1,n-2,n-1]]=0;dk=-(wl.conj()@Nn)/den;out[name]=dk
    return k1 if spatial_mode_flag else Om1,out,s
if __name__=='__main__':
    Re=float(sys.argv[1]);F=86e-6;A=float(sys.argv[2]);mode=sys.argv[3]
    if mode=='spatial':
        k1,o,s=run(Re,F,A,True);Lin_=lambda: None
        print('Re %g spatial: alpha=%.6f%+.6fj  (null sing val %.1e)'%(Re,k1.real,k1.imag,s))
        for kname,dk in o.items(): print('  %-8s d alpha = %+.4e %+.4ej   d alpha_i / A^2 = %+.4f'%(kname,dk.real,dk.imag,dk.imag/A**2))
    else:
        Om,o,s=run(Re,F,A,False)
        print('Re %g temporal alpha=%s: Omega=%.6f%+.6fj (null sing val %.1e)'%(Re,sys.argv[4],Om.real,Om.imag,s))
        for kname,dk in o.items(): print('  %-8s d Omega = %+.4e %+.4ej   d sigma / A^2 = %+.4f'%(kname,dk.real,dk.imag,dk.imag/A**2))
