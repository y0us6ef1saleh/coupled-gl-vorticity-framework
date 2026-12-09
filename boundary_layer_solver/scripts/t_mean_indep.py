"""Independent tests of the NPSE mean-flow mode (0,0), parallel Blasius, one 2-D wave:
 T1  forcing of the mean mode from _nl  vs  d<uv>/dy + d<u^2>/dx   (evaluated from an Orr-Sommerfeld eigenfunction obtained from the polynomial (v-form) spatial operator)
 T2  quasi-steady spatial solution ubar = e^{-2 Phi} g(y):  independent BVP (scipy solve_bvp)  vs  one NPSE step of the (0,0) mode from the exact state (error should be O(dx))"""
import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline
from blsolver import npse, spatial, profiles as P, Grid
Re=float(sys.argv[1]);F=float(sys.argv[2]);A=float(sys.argv[3]);om=F*Re
Np=npse.NPSE(Re,omega=om,N=100,H=1,mode='parallel',stretch=10.0,modes=[(1,0),(0,0)]);n=Np.nb;g=Np.grid;y=g.y
prof=P.blasius(ymax=40);gg=Grid(100,0,40,stretch=10);al0=spatial.spatial_mode(gg,prof,Re,om,0.0,om/0.4+0.0j)
a,q=Np.init_local(al0);q=q*A/abs(q[:n]).max();uh,vh=q[:n],q[n:2*n]
# --- independent eigenfunction from the polynomial (v-form) operator
Apol=spatial.polynomial_matrices(gg,prof,Re,om,0.0);alpha=a
Pm=sum(Apol[p]*alpha**p for p in range(5));Um,S,Vh=np.linalg.svd(Pm);vn=Vh[-1].conj()[:n]   # null vector, v-component
Dd=g.D;un=1j*(Dd@vn)/alpha
k=np.argmax(abs(un));s=uh[k]/un[k];un*=s;vn*=s
print('Re %g omega %.5f alpha %.6f%+.6fj ; |u_NPSE-u_OS|/|u| = %.2e  |v diff|/|v| = %.2e  (smallest singular value %.1e)'%(Re,om,alpha.real,alpha.imag,abs(uh-un).max()/abs(un).max(),abs(vh-vn).max()/abs(vn).max(),S[-1]))
ai=alpha.imag
Fu_ind=Dd@(2*np.real(un*np.conj(vn)))-4*ai*abs(un)**2          # d<uv>/dy + d<u^2>/dx  (Phi'=alpha_i, amplitude e^{-Phi})
Fv_ind=None
st=Np.zero_state();st[(1,0)]=q.copy();Fm=Np._nl(st,alpha,0.0,{m:np.zeros(4*n,complex) for m in st})[(0,0)]
print('T1 forcing of (0,0), u-comp: max|F| %.3e ; |F_NPSE - F_indep| max %.2e (rel %.2e)'%(abs(Fu_ind).max(),abs(Fm[0]-Fu_ind).max(),abs(Fm[0]-Fu_ind).max()/abs(Fu_ind).max()))
# also with the OS eigenfunction in both: forcing evaluated from un,vn through _nl
q2=np.zeros(4*n,complex);q2[:n]=un;q2[n:2*n]=vn;q2[2*n:3*n]=0;st2=Np.zero_state();st2[(1,0)]=q2;Fm2=Np._nl(st2,alpha,0.0,{m:np.zeros(4*n,complex) for m in st2})[(0,0)]
print('   same with OS eigenfunction in _nl: rel diff %.2e'%(abs(Fm2[0]-Fu_ind).max()/abs(Fu_ind).max()))
# --- T2: independent BVP for g(y):  g'' = Re (-2 ai U g + w U_y + F),  w' = 2 ai g ;  g(0)=w(0)=0, g(Y)=0 ; ubar_x=-2ai ubar
Fs=CubicSpline(y,Fu_ind.real);Us=CubicSpline(y,prof(y)[0]);Uys=CubicSpline(y,prof(y)[1])
Y=y.max()
def f(t,Z): return np.vstack([Z[1],Re*(-2*ai*Us(t)*Z[0]+Z[2]*Uys(t)+Fs(t)),2*ai*Z[0]])
def bc(Za,Zb): return np.array([Za[0],Za[2],Zb[0]])
t=np.concatenate([np.linspace(0,10,400),np.linspace(10,Y,400)[1:]]);sol=solve_bvp(f,bc,t,np.zeros((3,t.size)),tol=1e-10,max_nodes=200000)
print('BVP status',sol.status,sol.message,'max g %.3e'%abs(sol.sol(y)[0]).max())
gex=sol.sol(y)[0];wex=sol.sol(y)[2]
for dx in (8.0,4.0,2.0,1.0,0.5,0.25,0.125):
    Phi_n=ai*dx;st_n=Np.zero_state();st_n[(1,0)]=q.copy()
    Fn=Np._nl(st_n,alpha,Phi_n,{m:np.zeros(4*n,complex) for m in st_n})[(0,0)]
    qprev=np.zeros(4*n,complex);qprev[:n]=gex;qprev[n:2*n]=wex
    qn=Np._solve_mode(Np.x0+dx,dx,(0,0),alpha,qprev,Fn)
    ex=np.exp(-2*ai*dx)
    eu=abs(qn[:n]-gex*ex).max()/abs(gex).max();ev=abs(qn[n:2*n]-wex*ex).max()/abs(wex).max()
    print('T2 dx=%g: one-step error  u %.2e  v %.2e   (backward Euler: ~ dx)'%(dx,eu,ev))
