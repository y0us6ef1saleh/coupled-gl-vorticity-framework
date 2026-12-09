"""NPSE tests: (1) A->0 reproduces LPSE, (2) parallel-flow NPSE harmonic (Landau) alpha_i shift equals the temporal Galerkin value -Re(nu)/c_g (nu adjoint-projected, harmonics slaved, no mean flow). ~2 min."""
import sys;import os;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse, npse, spatial, profiles as P, Grid, Solver, linear as Lin, diagnostics as Dg
Rn=728.6378689344631;F=1e-4;al=0.20758168555487463+0j
prof=P.blasius(ymax=40);g=Grid(120,0,40,stretch=10)
cg=spatial.group_velocity(g,prof,Rn,al.real,0.0);print('group velocity',cg)
# ---- Galerkin reference: g1(A) with slaved harmonics (2,0),(3,0), dU=0, v(y*)=A
sol=Solver(prof,Rn,al.real,0.0,[(1,0),(2,0),(3,0)],N=120,y1=40,dt=0.05,stretch=10.0)
lam,v,e=Lin.eigenvector_v_eta(sol.grid,prof,Rn,al.real,0.0);ys=float(sol.y[int(np.argmax(abs(v)))])
sol.ystar=ys
nb=sol.nb;N=sol.N;Om=lam.imag;dU=np.zeros(nb)
LAM,X,PSI=Dg.chain_eigsystem(sol,dU,{},[(1,0)],Om);print('chain eig',LAM,'vs',lam)
def gal_g1(A):
    vv=v/sol.grid.interp(v,ys)*A;harm=[(2,0),(3,0)];Vn={m:np.zeros(nb,complex) for m in sol.modes};En={m:np.zeros(nb,complex) for m in sol.modes};Vn[(1,0)]=vv.astype(complex)
    def resid(h):
        Vd={k:x.copy() for k,x in Vn.items()}
        for i,m in enumerate(harm): Vd[m]=h[i*nb:(i+1)*nb]
        nlv,_=sol.nl(dU,Vd,En,out_modes=harm);out=[]
        for m in harm:
            Ai,B,Aei,Be,k2,L,Linv=sol.M[m];lh=1j*m[0]*Om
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
    d1=Dg._rhs_chain(sol,dU,Vn,En,[(1,0)])[(1,0)][0];v1=Vn[(1,0)]
    r=Dg._rhs_chain(sol,dU,Vn,En,[(1,0)])[(1,0)];rhs=np.concatenate([r[0],r[1]]);xv=np.concatenate([Vn[(1,0)],En[(1,0)]])
    nu=(PSI@(rhs-LAM*xv))/(PSI@xv)*1.0   # adjoint-projected shift, PSI normalised with PSI@X=1 where X has v(y*)=1
    return ((sol.w@(np.conj(v1)*d1))/(sol.w@abs(v1)**2)).real, nu
# ---- NPSE parallel, harmonics only (no mean flow)
res=[]
for A in (5e-4,):
    N_=npse.NPSE(Rn,F=F,N=100,H=3,mode='parallel',stretch=10.0,modes=[(1,0),(2,0),(3,0)])
    a,st=N_.init_fund(al,1.0)
    # scale so that |v_hat(y*)| = A  (v component = index 1)
    q=st[(1,0)];vv=N_.grid.interp(q[N_.nb:2*N_.nb],ys);st[(1,0)]=q*(A/abs(vv))
    out=N_.march(N_.x0+400,20.0,st,a)
    da=out['alpha'][-1].imag-out['alpha'][0].imag;gg,nu=gal_g1(A)
    print('A=%.0e NPSE d alpha_i=%+.4e | Galerkin g1(L2,fixed shape)=%+.4e adjoint shift Re nu=%+.4e -> -nu/cg=%+.4e | ratio NPSE/adjoint %.3f'%(A,da,gg,nu.real,-nu.real/cg,da/(-nu.real/cg)))
    res.append(da/(-nu.real/cg))
# regression: tiny amplitude NPSE equals LPSE
Lp=pse.LPSE(Rn,F=F,N=80);a_,q_=Lp.init_local(al);X,AL,Q,IT=Lp.march(Lp.x0+200,4.0,q_,a_)
Np=npse.NPSE(Rn,F=F,N=80,H=3);a2,st2=Np.init_fund(al,1e-9);o2=Np.march(Np.x0+200,4.0,st2,a2)
d=abs(o2['alpha']-AL).max()
ok1=d<1e-9;ok2=abs(res[0]-1)<0.06
print('%s  NPSE(A=1e-9) = LPSE: max|d alpha| = %.1e'%('PASS' if ok1 else 'FAIL',d))
print('%s  parallel NPSE harmonic Landau shift vs temporal Galerkin (adjoint-projected, via c_g): ratio %.3f at A=5e-4'%('PASS' if ok2 else 'FAIL',res[0]))
sys.exit(0 if ok1 and ok2 else 1)
