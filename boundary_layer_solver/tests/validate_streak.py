"""Streak (0,k) validation: (A) steady streak vs (v,eta) formulation, (B) transient march vs analytic solution in uniform flow. ~3 min."""
import sys;import os;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid, Solver, linear as Lin
th=np.deg2rad(45.);k2d=0.20758168555487463;Re2d=728.6378689344631
Re3=Re2d/np.cos(th);alpha=k2d*np.cos(th);beta=k2d*np.sin(th);omega=1e-4*Re2d*np.cos(th)
A=float(sys.argv[1]) if len(sys.argv)>1 else 2e-3
prof=P.blasius(ymax=40)
sol=Solver(prof,Re3,alpha,beta,[(1,1),(0,2)],N=120,y1=40,dt=0.05,stretch=10.0)
lam,v,e=Lin.eigenvector_v_eta(sol.grid,prof,Re3,alpha,beta);ys=float(sol.y[int(np.argmax(abs(v)))])
nb=sol.nb;N=sol.N;sc=A/sol.grid.interp(v,ys);v=v*sc;e=e*sc
print('eigenvalue',lam,' y*',ys)
# ---------------- Galerkin steady streak:  L^2 V/Re + nl_v = 0 ; L E/Re + nl_e = 0
V={m:np.zeros(nb,complex) for m in sol.modes};E={m:np.zeros(nb,complex) for m in sol.modes};V[(1,1)]=v.astype(complex);E[(1,1)]=e.astype(complex)
Ai,B,Aei,Be,k2,L,Linv=sol.M[(0,2)]
def resid(x):
    Vd={k_:a.copy() for k_,a in V.items()};Ed={k_:a.copy() for k_,a in E.items()};Vd[(0,2)]=x[:nb];Ed[(0,2)]=x[nb:]
    nlv,_=sol.nl(np.zeros(nb),Vd,Ed,out_modes=[(0,2)])
    rv=(L@L)@Vd[(0,2)]/sol.Re+nlv[(0,2)][0];rv=rv.copy();rv[0]=Vd[(0,2)][0];rv[N]=Vd[(0,2)][N];rv[1]=sol.D[0]@Vd[(0,2)];rv[N-1]=sol.D[N]@Vd[(0,2)]
    re=(L@Ed[(0,2)])/sol.Re+nlv[(0,2)][1];re=re.copy();re[0]=Ed[(0,2)][0];re[N]=Ed[(0,2)][N]
    return np.concatenate([rv,re])
n2=2*nb;R0=resid(np.zeros(n2,complex));J=np.zeros((2*n2,2*n2));d=1e-5
for j_ in range(n2):
    for kk_,p in enumerate((1.0,1j)):
        xx=np.zeros(n2,complex);xx[j_]=d*p;r=(resid(xx)-R0)/d;J[:n2,kk_*n2+j_]=r.real;J[n2:,kk_*n2+j_]=r.imag
s_=np.linalg.solve(J,-np.concatenate([R0.real,R0.imag]));x=s_[:n2]+1j*s_[n2:]
Vs=x[:nb];Es=x[nb:];b2=2*beta
us_g=-1j*Es/b2;vs_g=Vs;ws_g=1j*(sol.D@Vs)/b2
# ---------------- NPSE streak: fundamental from the same eigenvector, forcing from convective form, steady limit
Np=npse.NPSE(Re3,omega=omega,beta=beta,N=120,H=1,K=2,mode='parallel',stretch=10.0,modes=[(1,1),(0,2)])
assert abs(Np.grid.y-sol.y).max()<1e-12
k2s=alpha**2+beta**2;Dv=sol.D@v
u1=1j/k2s*(alpha*Dv-beta*e);w1=1j/k2s*(beta*Dv+alpha*e)
q1=np.zeros(4*nb,complex);q1[:nb]=u1;q1[nb:2*nb]=v;q1[2*nb:3*nb]=w1
st=Np.zero_state();st[(1,1)]=q1
F=Np._nl(st,alpha+0j,0.0,{m:np.zeros(4*nb,complex) for m in st})
q0=np.zeros(4*nb,complex)
for it in range(3): q0=Np._solve_mode(Np.x0,1e12,(0,2),0.0+0j,q0,F[(0,2)])
us_n,vs_n,ws_n=q0[:nb],q0[nb:2*nb],q0[2*nb:3*nb]
def rel(a,b): return abs(a-b).max()/abs(b).max()
print('streak steady, A=%g: max|u_s| = %.4e (Galerkin v-eta) vs %.4e (NPSE) | rel diff u %.2e, v %.2e, w %.2e'%(A,abs(us_g).max(),abs(us_n).max(),rel(us_n,us_g),rel(vs_n,vs_g),rel(ws_n,ws_g)))
# also the forcing in both forms differs by a gradient; show the u-forcing magnitude
okA=rel(us_n,us_g)<1e-4 and rel(vs_n,vs_g)<1e-6 and rel(ws_n,ws_g)<1e-6
print('%s  steady streak (0,2): NPSE (primitive, convective form) vs Galerkin (v,eta, rotational form): u %.1e v %.1e w %.1e'%('PASS' if okA else 'FAIL',rel(us_n,us_g),rel(vs_n,vs_g),rel(ws_n,ws_g)))

class Uni(npse.NPSE):
    def base(self,x):
        n=self.nb;z=np.zeros(n);return dict(U=np.ones(n),Uy=z,Ux=z,V=z,Vx=z,Re=self.Re0)
Re=1000.;b=0.3;H=40.
Np=Uni(Re,omega=0.0,beta=b,N=100,H=1,K=1,ymax=H,stretch=6.0,modes=[(0,1)])
y=Np.grid.y;n=Np.nb
Fu=np.exp(-((y-3.0)/1.5)**2)*1e-3
forc=np.zeros((3,n),complex);forc[0]=Fu
# analytic: sine series on [0,H]
M=400;kk=np.arange(1,M+1)*np.pi/H;yy=np.linspace(0,H,20001)
fn=np.array([2/H*np.trapezoid(np.exp(-((yy-3.0)/1.5)**2)*1e-3*np.sin(k*yy),yy) for k in kk])
mu=(kk**2+b**2)/Re
def exact(x): return (-(fn*(1-np.exp(-mu*x))/mu)[None,:]*np.sin(np.outer(y,kk))).sum(1)
for dx in (1.0,):
    q=np.zeros(4*n,complex);x=0.0;res=[]
    checks={100.0,1000.0,5000.0,20000.0}
    nst=int(20000/dx)
    for i in range(nst):
        q=Np._solve_mode(x+dx,dx,(0,1),0.0+0j,q,forc);x+=dx
        if round(x,6) in checks:
            ue=exact(x);res.append((x,abs(q[:n]-ue).max()/abs(ue).max(),abs(ue).max()))
    okB=all(r[1]<1e-3 for r in res)
    print('%s  uniform-flow streak march vs analytic sine series: '%('PASS' if okB else 'FAIL')+'dx=%g: '%dx+' | '.join('x=%g: u_max %.3e, rel err %.2e'%(r[0],r[2],r[1]) for r in res))
import sys
sys.exit(0 if (okA and okB) else 1)
# 
q2=Np._solve_mode(x+dx,dx,(0,1),0.0+0j,q,forc);ux=(q2[:n]-q[:n])/dx
cont=ux+Np.grid.D@q2[n:2*n]+1j*b*q2[2*n:3*n];print('continuity residual (interior) %.2e vs |u_x| %.2e'%(abs(cont[1:-1]).max(),abs(ux).max()))
