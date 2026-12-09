import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse, npse, spatial, profiles as P, Grid, Solver, linear as Lin, diagnostics as Dg
F=1e-4;Rn=float(sys.argv[1]);prof=P.blasius(ymax=40);g=Grid(120,0,40,stretch=10)
al=spatial.spatial_mode(g,prof,Rn,F*Rn,0.0);print('Re',Rn,'spatial alpha',al)
# temporal at alpha_r (real): eigenvalue lam (complex)
sol=Solver(prof,Rn,al.real,0.0,[(1,0),(2,0),(3,0)],N=120,y1=40,dt=0.05,stretch=10.0)
lam,v,e=Lin.eigenvector_v_eta(sol.grid,prof,Rn,al.real,0.0);ys=float(sol.y[int(np.argmax(abs(v)))]);sol.ystar=ys
nb=sol.nb;N=sol.N;dU=np.zeros(nb);cg=spatial.group_velocity(g,prof,Rn,al.real,0.0)
print('temporal lam',lam,' c_g',cg,' -sigma/cg=',-lam.real/cg,' vs alpha_i',al.imag)
LAM,X,PSI=Dg.chain_eigsystem(sol,dU,{},[(1,0)],lam.imag)
def nu_adj(A,lh_complex=True):
    vv=v/sol.grid.interp(v,ys)*A;harm=[(2,0),(3,0)];Vn={m:np.zeros(nb,complex) for m in sol.modes};En={m:np.zeros(nb,complex) for m in sol.modes};Vn[(1,0)]=vv.astype(complex)
    def resid(h):
        Vd={k:x.copy() for k,x in Vn.items()}
        for i,m in enumerate(harm): Vd[m]=h[i*nb:(i+1)*nb]
        nlv,_=sol.nl(dU,Vd,En,out_modes=harm);out=[]
        for m in harm:
            Ai,B,Aei,Be,k2,L,Linv=sol.M[m];lh=m[0]*lam if lh_complex else 1j*m[0]*lam.imag
            rv=lh*(L@Vd[m])-((L@L)@Vd[m]/sol.Re+nlv[m][0]);rv[0]=Vd[m][0];rv[N]=Vd[m][N];rv[1]=sol.D[0]@Vd[m];rv[N-1]=sol.D[N]@Vd[m];out.append(rv)
        return np.concatenate(out)
    n=len(harm)*nb;h=np.zeros(n,complex)
    for it in range(3):
        R=resid(h);J=np.zeros((2*n,2*n));d=1e-6
        for j in range(n):
            for k,p in enumerate((1.0,1j)):
                hh=h.copy();hh[j]+=d*p;r=(resid(hh)-R)/d;J[:n,k*n+j]=r.real;J[n:,k*n+j]=r.imag
        s=np.linalg.solve(J,-np.concatenate([R.real,R.imag]));h=h+s[:n]+1j*s[n:]
    for i,m in enumerate(harm): Vn[m]=h[i*nb:(i+1)*nb]
    r=Dg._rhs_chain(sol,dU,Vn,En,[(1,0)])[(1,0)];rhs=np.concatenate([r[0],r[1]]);xv=np.concatenate([Vn[(1,0)],En[(1,0)]])
    return (PSI@(rhs-LAM*xv))/(PSI@xv)
# NPSE parallel harmonics only
A0=5e-4
Np=npse.NPSE(Rn,F=F,N=100,H=3,mode='parallel',stretch=10.0,modes=[(1,0),(2,0),(3,0)]);a,st=Np.init_fund(al,1.0)
q=st[(1,0)];st[(1,0)]=q*(A0/abs(Np.grid.interp(q[Np.nb:2*Np.nb],ys)))
out=Np.march(Np.x0+300,10.0,st,a)
for i in (10,20,30):
    A=A0*np.exp(-out['Phi'][i]);da=out['alpha'][i].imag-al.imag
    nuc=nu_adj(A,True);nur=nu_adj(A,False)
    print('x-x0=%3d A(x)=%.3e  NPSE d alpha_i=%+.4e | temporal adj shift(full-complex harmonics) -nu/cg=%+.4e ratio %.3f | (Im-only harmonics) %+.4e ratio %.3f'%(out['x'][i]-Np.x0,A,da,-nuc.real/cg,da/(-nuc.real/cg),-nur.real/cg,da/(-nur.real/cg)))
