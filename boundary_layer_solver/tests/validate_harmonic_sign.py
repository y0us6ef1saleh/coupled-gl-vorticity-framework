"""Regression test for the slaved-harmonic frequency convention (2-D Blasius wave at neutral Re, dU=0). Run from the package root: python tests/validate_harmonic_sign.py"""
import sys,time;import os;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import numpy as np, warnings;warnings.filterwarnings('ignore')
from scipy.optimize import brentq
from blsolver import Solver, profiles as P, spatial, Grid, linear as Lin, diagnostics as Dg
F=1e-4;Rn=728.6378689344631;prof=P.blasius(ymax=40);al=0.20758168555487463
A=float(sys.argv[1]) if len(sys.argv)>1 else 2e-3;T=float(sys.argv[2]) if len(sys.argv)>2 else 400
sol=Solver(prof,Rn,al,0.0,[(1,0),(2,0),(3,0)],N=120,y1=40,dt=0.05,stretch=10.0)
lam,v,e=Lin.eigenvector_v_eta(sol.grid,prof,Rn,al,0.0);print('lambda',lam)
ys=float(sol.y[int(np.argmax(abs(v)))]);sol.ystar=ys
v=v/sol.grid.interp(v,ys)*A
V={m:np.zeros(sol.nb,complex) for m in sol.modes};E={m:np.zeros(sol.nb,complex) for m in sol.modes};V[(1,0)]=v.astype(complex)
dU=np.zeros(sol.nb)
# slaved harmonics (steady in the frame of the wave), growth g1 with both sign choices
nb=sol.nb;N=sol.N;Om=lam.imag
def g1(sign):
    harm=[(2,0),(3,0)];Vn={m:np.zeros(nb,complex) for m in sol.modes};En={m:np.zeros(nb,complex) for m in sol.modes};Vn[(1,0)]=v.astype(complex)
    def resid(h):
        Vd={k:x.copy() for k,x in Vn.items()};
        for i,m in enumerate(harm): Vd[m]=h[i*nb:(i+1)*nb]
        nlv,_=sol.nl(dU,Vd,En,out_modes=harm);out=[]
        for m in harm:
            Ai,B,Aei,Be,k2,L,Linv=sol.M[m];lh=sign*1j*m[0]*Om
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
    d1=Dg._rhs_chain(sol,dU,Vn,En,[(1,0)])[(1,0)][0];vv=Vn[(1,0)]
    return ((sol.w@(np.conj(vv)*d1))/(sol.w@abs(vv)**2)).real,Vn

res={}
for sg in (+1,-1):
    gg,Vn=g1(sg);V={m:Vn[m].copy() for m in Vn};E={m:np.zeros(nb,complex) for m in sol.modes};dU=np.zeros(sol.nb);prev=None;rec=[]
    for s_ in range(int(20/sol.dt)):
        dU,prev=sol.step(dU,V,E,prev);dU=np.zeros(sol.nb);prev=(prev[0],0.0)
        if (s_+1)%int(10/sol.dt)==0 or s_==0: rec.append((abs(sol.grid.interp(V[(1,0)],ys)),abs(sol.grid.interp(V[(2,0)],ys))))
    rec=np.array(rec);res[sg]=(rec[0,1],rec[-1,1],gg,(np.log(rec[1,0])-np.log(rec[0,0]))/10)
    print('sign',sg,'predicted g1 %.3e | simulated dln|v11|/dt over 60: %.3e | |v22(y*)| start %.3e end %.3e'%(gg,(np.log(rec[1,0])-np.log(rec[0,0]))/10,rec[0,1],rec[-1,1]))

d1=abs(res[1][1]/res[1][0]-1);d2=abs(res[-1][1]/res[-1][0]-1)
ok=d1<0.01 and d2>0.5 and abs(res[1][3]/res[1][2]-1)<0.2
print('%s  slaved harmonic frequency: hsign=+1 keeps |v22| steady (drift %.1e), hsign=-1 does not (drift %.1e); simulated/predicted growth %.2f'%('PASS' if ok else 'FAIL',d1,d2,res[1][3]/res[1][2]))
import sys;sys.exit(0 if ok else 1)
