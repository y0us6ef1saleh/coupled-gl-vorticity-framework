import sys,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse, npse, spatial, profiles as P, Grid, Solver, linear as Lin, diagnostics as Dg
th=np.deg2rad(45.);k2d=0.20758168555487463;Re2d=728.6378689344631;F2d=1e-4
Re3=Re2d/np.cos(th);alpha=k2d*np.cos(th);beta=k2d*np.sin(th);omega=F2d*Re2d*np.cos(th)
print('Re3',Re3,'alpha',alpha,'beta',beta,'omega',omega)
prof=P.blasius(ymax=40);g=Grid(120,0,40,stretch=10)
al=spatial.spatial_mode(g,prof,Re3,omega,beta,alpha+0j);print('3D spatial mode (should be neutral):',al)
cg=spatial.group_velocity(g,prof,Re3,alpha,beta);print('c_g',cg)
use_streak=sys.argv[1]=='streak';A=float(sys.argv[2])
modes_gal=[(1,1),(2,2)]+([(0,2)] if use_streak else [])
sol=Solver(prof,Re3,alpha,beta,modes_gal,N=120,y1=40,dt=0.05,stretch=10.0)
lam,v,e=Lin.eigenvector_v_eta(sol.grid,prof,Re3,alpha,beta);ys=float(sol.y[int(np.argmax(abs(v)))]);sol.ystar=ys
print('temporal lam',lam)
nb=sol.nb;N=sol.N;dU=np.zeros(nb);LAM,X,PSI=Dg.chain_eigsystem(sol,dU,{},[(1,1)],lam.imag)
sc=A/sol.grid.interp(v,ys);vv=v*sc;ee=e*sc
harm=[m for m in modes_gal if m!=(1,1)]
Vn={m:np.zeros(nb,complex) for m in sol.modes};En={m:np.zeros(nb,complex) for m in sol.modes};Vn[(1,1)]=vv.astype(complex);En[(1,1)]=ee.astype(complex)
def setx(Vd,Ed,h):
    o=0
    for m in harm: Vd[m]=h[o:o+nb].copy();o+=nb
    for m in harm:
        if m[1]>0: Ed[m]=h[o:o+nb].copy();o+=nb
def resid(h):
    Vd={k:x.copy() for k,x in Vn.items()};Ed={k:x.copy() for k,x in En.items()};setx(Vd,Ed,h)
    nlv,_=sol.nl(dU,Vd,Ed,out_modes=harm);out=[]
    for m in harm:
        Ai,B,Aei,Be,k2,L,Linv=sol.M[m];lh=m[0]*lam
        rv=lh*(L@Vd[m])-((L@L)@Vd[m]/sol.Re+nlv[m][0]);rv[0]=Vd[m][0];rv[N]=Vd[m][N];rv[1]=sol.D[0]@Vd[m];rv[N-1]=sol.D[N]@Vd[m];out.append(rv)
    for m in harm:
        if m[1]>0:
            Ai,B,Aei,Be,k2,L,Linv=sol.M[m];lh=m[0]*lam
            re=lh*Ed[m]-((L@Ed[m])/sol.Re+nlv[m][1]);re[0]=Ed[m][0];re[N]=Ed[m][N];out.append(re)
    return np.concatenate(out)
n=len(harm)*nb+sum(1 for m in harm if m[1]>0)*nb;h=np.zeros(n,complex)
for it in range(3):
    R=resid(h);J=np.zeros((2*n,2*n));d=1e-6
    for j in range(n):
        for kk,p in enumerate((1.0,1j)):
            hh=h.copy();hh[j]+=d*p;r=(resid(hh)-R)/d;J[:n,kk*n+j]=r.real;J[n:,kk*n+j]=r.imag
    s=np.linalg.solve(J,-np.concatenate([R.real,R.imag]));h=h+s[:n]+1j*s[n:]
setx(Vn,En,h)
r=Dg._rhs_chain(sol,dU,Vn,En,[(1,1)])[(1,1)];rhs=np.concatenate([r[0],r[1]]);xv=np.concatenate([Vn[(1,1)],En[(1,1)]])
nu=(PSI@(rhs-LAM*xv))/(PSI@xv);print('temporal adjoint shift nu=',nu,' -Re nu/cg =',-nu.real/cg)
# NPSE
Np=npse.NPSE(Re3,omega=omega,beta=beta,N=100,H=2,K=2,mode='parallel',stretch=10.0,modes=[(1,1)]+[m for m in harm])
a,st=Np.init_fund(al,1.0);q=st[(1,1)];st[(1,1)]=q*(A/abs(Np.grid.interp(q[Np.nb:2*Np.nb],ys)))
L=float(sys.argv[3]);dx=float(sys.argv[4]);t=time.time()
out=Np.march(Np.x0+L,dx,st,a,relax=1.0)
da=out['alpha'].imag-al.imag
idx=np.linspace(0,len(da)-1,8).astype(int)
for i in idx: print('x-x0=%6.0f d alpha_i=%+.4e  ratio to temporal %.3f'%(out['x'][i]-Np.x0,da[i],da[i]/(-nu.real/cg)),flush=True)
print('converged all steps:',out['conv'].all(),' outer its max',out['its'].max(),'time %.0fs'%(time.time()-t))
