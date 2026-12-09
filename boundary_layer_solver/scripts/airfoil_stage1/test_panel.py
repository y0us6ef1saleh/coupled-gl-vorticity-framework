"""Exact check: Joukowski airfoil (Kutta) vs Hess-Smith; also circle (no-Kutta need) is skipped."""
import sys;sys.path.insert(0,'airfoil');import numpy as np
from panel import *
a=1.0;lam=0.08;mu=0.05;z0=complex(-lam,mu);R=abs(a-z0);alpha=np.radians(4.0)
# Kutta: dw/dzeta=0 at zeta=a -> Gamma
dwd=lambda z,G:np.exp(-1j*alpha)-R**2*np.exp(1j*alpha)/(z-z0)**2+1j*G/(2*np.pi*(z-z0))
G=-2*np.pi*(a-z0)*(np.exp(-1j*alpha)-R**2*np.exp(1j*alpha)/(a-z0)**2)/1j
print('Gamma (should be real):',G)
G=G.real
n=400;th=np.linspace(0,2*np.pi,n+1)[::-1]            # clockwise in zeta -> check orientation below
zeta=z0+R*np.exp(1j*np.linspace(0,2*np.pi,n+1)); z=zeta+a**2/zeta
# make ordering CCW starting at TE (zeta=a): increasing theta from theta0 gives CCW for the airfoil if area>0
X=z.real;Y=z.imag
area=0.5*np.sum(X[:-1]*Y[1:]-X[1:]*Y[:-1]);print('signed area',area)
if area<0: zeta=zeta[::-1];z=z[::-1];X=z.real;Y=z.imag
r=solve(X,Y,4.0)
zm=0.5*(zeta[1:]+zeta[:-1]);zmm=zm+a**2/zm   # approx midpoints in zeta (circle chord), good enough to compare via nearest surface point below
dz=1-a**2/zeta**2
V=np.abs(dwd(zeta,G)/ dz)    # exact speed at nodes (TE singular point excluded)
# compare at panel midpoints via interpolation on arclength using node values (exclude 3% near TE)
# exact speed at the midpoint: evaluate at zeta of the exact midpoint (angle average)
ang=np.angle(zeta-z0);ang=np.unwrap(ang);am=0.5*(ang[1:]+ang[:-1]);zmid=z0+R*np.exp(1j*am);Vex=np.abs(dwd(zmid,G)/(1-a**2/zmid**2))
# sign: panel Vt along CCW ordering -> speed magnitude |Vt|
err=np.abs(np.abs(r['Vt'])-Vex)/Vex;msk=(np.hypot(r['xm']-X[0],r['ym']-Y[0])>0.05)
print('N=%d: max rel err in speed away from TE (>0.05 chord) %.4f, mean %.5f'%(n,err[msk].max(),err[msk].mean()))
n2=200
ae=np.abs(np.abs(r['Vt'])-Vex)
i=np.argmax(np.where(msk,err,0));print('worst rel at x=%.3f y=%.3f, Vex=%.3f'%(r['xm'][i],r['ym'][i],Vex[i]))
m2=msk&(Vex>0.3);print('rel err where exact speed>0.3: max %.4f; abs err max (all, msk) %.4f'%(err[m2].max(),ae[msk].max()))
print('lift: panel Cl=2*Gamma_total/c ->',end=' ');gtot=r['gamma']*r['l'].sum();print('gamma*perimeter %.4f vs exact |Gamma| %.4f'%(abs(gtot),abs(G)))
idx=np.argsort(-ae*msk)[:6]
for i in idx: print('  x=%.3f y=%.3f  panel %.4f exact %.4f  signed panel %.4f'%(r['xm'][i],r['ym'][i],abs(r['Vt'][i]),Vex[i],r['Vt'][i]))
for i in range(0,len(X)-1,40): print('  i=%d x=%.3f y=%.3f Vt=%.4f Vex=%.4f'%(i,r['xm'][i],r['ym'][i],r['Vt'][i],Vex[i]))
for n_ in (200,400,800):
    th=np.linspace(0,2*np.pi,n_+1);zt=z0+R*np.exp(1j*th);zz=zt+a**2/zt
    if 0.5*np.sum(zz.real[:-1]*zz.imag[1:]-zz.real[1:]*zz.imag[:-1])<0: zt=zt[::-1];zz=zz[::-1]
    rr=solve(zz.real,zz.imag,4.0);an=np.unwrap(np.angle(zt-z0));amm=0.5*(an[1:]+an[:-1]);zm_=z0+R*np.exp(1j*amm);ve=np.abs(dwd(zm_,G)/(1-a**2/zm_**2))
    far=np.hypot(rr['xm']-zz.real[0],rr['ym']-zz.imag[0])>0.4   # >0.1 chord from the cusp TE (chord=4)
    e=np.abs(np.abs(rr['Vt'])-ve)/ve;far=far&(ve>0.3);print('N=%d: speed rel err (>0.1c from TE, exact speed>0.3): max %.4f mean %.5f | Gamma err %.2f%%'%(n_,e[far].max(),e[far].mean(),100*(abs(rr['gamma']*rr['l'].sum())/abs(G)-1)))
