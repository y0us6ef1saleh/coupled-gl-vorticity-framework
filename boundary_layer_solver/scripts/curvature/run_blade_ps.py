"""Stage 3 application: Goertler indicator on an attached, accelerating concave (pressure-side-like) blade wall with PRESCRIBED Ue(s) and radius R.
usage: run_blade_ps.py Rec Rc(=R/c) tag.  Ue(s)=1+0.9*tanh(s/0.3) accelerating, then ~flat; constant concave radius.  Local profile -> neutral G_theta (min over lam_d* in 0.2..0.6, converged range)
and temporal growth sigma at the actual G_theta; also with spanwise-axis rotation Rh."""
import sys,pickle;sys.path.insert(0,'.')
import numpy as np
from scipy.optimize import brentq
from blsolver.bl import BL
from blsolver.gortler import cheb,sigma_max,spurious
Rec=float(sys.argv[1]);Rc=float(sys.argv[2]);tag=sys.argv[3];sq=np.sqrt(Rec)
Ue=lambda s:1+0.9*np.tanh(s/0.3); dUe=lambda s:0.9/0.3/np.cosh(s/0.3)**2
bl=BL(sq,lambda x:Ue(x/sq),lambda x:dUe(x/sq)/sq,xend=0.9*sq,dx=0.5,N=70,x0=0.004*sq)
yb=np.asarray(bl.grid.y); order=np.argsort(yb)
N=70;D1,xc=cheb(N);a=4.0;ym=40.0;b=1+2*a/ym;yg=a*(1+xc)/(b-xc);yx=a*(b+1)/(b-xc)**2;Dg=np.diag(1/yx)@D1
def local(U,Re):   # U: dimensional-ish profile on bl grid -> delta*-scaled profile
    u=np.asarray(U)[order]/np.asarray(U)[order][-1];y=yb[order]; ds=np.trapezoid(1-u,y); th=np.trapezoid(u*(1-u),y)
    ug=np.interp(yg*ds,y,u);Ug1=Dg@ug;return ug,Ug1,ds,th
out=[]
for x,U in zip(bl.xs[::40],bl.Us[::40]):
    s=x/sq;ue=Ue(s);ug,u1,ds,th=local(U,sq)
    Reth=ue*th*sq;thp=th/sq;G=Reth*np.sqrt(thp/Rc);Hh=ds/th
    row=[s,ue,Hh,Reth,G]
    for Rh in (0.0,):
        ex=spurious(yg,Dg,ug,u1,0.3,1000.0)
        exs={lam_:spurious(yg,Dg,ug,u1,lam_,1000.0) for lam_ in (0.2,0.3,0.45,0.6)}
        f=lambda G2,lam: sigma_max(yg,Dg,ug,u1,lam,1000.0,-G2/1000.0**2,exclude=exs[lam])[0].real
        try: Gc=min(np.sqrt(brentq(lambda g2: f(g2,lam),1e-3,1e5,xtol=1e-6))*(th/ds)**1.5 for lam in (0.2,0.3,0.45,0.6))
        except Exception: Gc=np.nan
        row+= [Gc, G/Gc if Gc==Gc else np.nan]
        # temporal growth (units Ue/delta*) at actual G (lam_d*=0.3), Re=1000 scaling
        G2=(G/(th/ds)**1.5)**2; lam=0.3
        sg=sigma_max(yg,Dg,ug,u1,lam,1000.0,-G2/1000.0**2,exclude=exs[0.3])[0].real*1000.0  # sigma*Re in (U/delta*)... see note
        row.append(sg)
    out.append(row)
out=np.array(out);pickle.dump(out,open('curv/blade_%s.pkl'%tag,'wb'))
print('s/c  Ue  H  Re_theta  G_theta  G_theta,c  G/Gc  sigma*Re')
for r in out[::max(1,len(out)//16)]: print('%.3f %.3f %.3f %7.0f %7.3f %7.3f %6.2f %9.3g'%tuple(r))
