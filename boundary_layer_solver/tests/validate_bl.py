"""Non-similar BL solver (bl.py): vs Blasius, vs Falkner-Skan (x^m), and LPSE on the numerical base vs LPSE on the exact FS base. ~2 min."""
import sys,os;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver.bl import BL, LPSE_BL, fs_profile
from blsolver.pse import LPSE
R0=758.;x0=R0/1.72078**2;ok=True
def chk(name,val,tol):
    global ok;p=val<tol;ok&=p;print('%s  %s: %.2e (tol %.0e)'%('PASS' if p else 'FAIL',name,val,tol))
bl=BL(R0,lambda x:1.0+0*x,dUe=lambda x:0*x,xend=760.,dx=1.0);L=LPSE(R0,F=1e-4,N=100,stretch=10.0)
e=max(abs(bl.at(x)[k]-L.base(x)[k]).max() for x in (300.,500.,750.) for k in ('U','V','Ux','Vx','Uy'));chk('Blasius: all base fields vs exact similarity (dx=1)',e,1e-5)
def fs(m,x):
    sol=fs_profile(m);y=bl.grid.y;Ue=(x/x0)**m;eta=np.sqrt((m+1)/2*R0*Ue/x)*y;f,f1,f2=sol.sol(np.minimum(eta,40.0))[:3]
    return Ue*f1,-np.sqrt(2*Ue/((m+1)*R0*x))*((m+1)/2*f+(m-1)/2*eta*f1),Ue*f2*np.sqrt((m+1)/2*R0*Ue/x),eta
for m in (0.05,-0.04):
    bl=BL(R0,lambda x,m=m:(x/x0)**m,dUe=lambda x,m=m:m*(x/x0)**(m-1)/x0,xend=800.,dx=1.0)
    for x in (500.,780.):
        U,V,Uy,eta=fs(m,x);b=bl.at(x);i=eta<39
        chk('Falkner-Skan m=%g x=%g: U / V / U_y'%(m,x),max(abs(b['U']-U).max(),abs(b['V'][i]-V[i]).max(),abs(b['Uy']-Uy).max()),2e-5)
m=0.05
bl=BL(R0,lambda x:(x/x0)**m,dUe=lambda x:m*(x/x0)**(m-1)/x0,xend=520.,dx=0.5)
class LFS(LPSE):
    def base(s,x):
        h=1e-3*x;U,V,Uy,_=fs(m,x);Up,Vp,_,_=fs(m,x+h);Um,Vm,_,_=fs(m,x-h);return dict(U=U,V=V,Uy=Uy,Ux=(Up-Um)/(2*h),Vx=(Vp-Vm)/(2*h),Re=R0)
r={}
for name,Lp in (('BL',LPSE_BL(bl,F=1e-4,stretch=10.0,ymax=40.0)),('FS',LFS(R0,F=1e-4,N=100,stretch=10.0))):
    a,q=Lp.init_local(0.25-0.003j);X,AL,Q,its=Lp.march(500.,4.0,q,a);r[name]=(AL,np.array([Lp.umax(qq) for qq in Q]))
chk('LPSE on numerical BL base vs exact FS base: max|d alpha|',abs(r['BL'][0]-r['FS'][0]).max(),1e-4)
chk('LPSE on numerical BL base vs exact FS base: shape-amplitude rel diff',abs(r['BL'][1][-1]/r['FS'][1][-1]-1),1e-4)
print('ALL PASS' if ok else 'FAILURES');sys.exit(0 if ok else 1)
