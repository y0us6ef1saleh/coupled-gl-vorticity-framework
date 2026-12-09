"""Independent check of the BL solver on a real airfoil Ue: von Karman momentum-integral identity
 d theta/dx + (2+H) theta Ue'/Ue = tau_w/Ue^2 ,  tau_w = u_y(0)/Re0  (attached part, direct BL, no plateau)."""
import sys;sys.argv=['x','0012','0',sys.argv[1] if len(sys.argv)>1 else '5e5','dbg','70','2','2','direct'];sys.path.insert(0,'.');sys.path.insert(0,'airfoil')
src=open('airfoil/run_airfoil.py').read().split("t=time.time();bl=BL")[0]
exec(src)
for NBx,dxx in ((70,0.5),(70,0.25),(100,0.5)):
    bl=BL(sq,Uef,dUef,xend=0.58*sq,dx=dxx,N=NBx,x0=x0);D=bl.grid.D;yg=bl.grid.y;X=np.array(bl.xs);Us=np.array(bl.Us)
    th=[];Hh=[];tw=[]
    for x,u in zip(X,Us):
        Ue_=Uef(x);th.append(np.trapezoid(u/Ue_*(1-u/Ue_),yg));Hh.append(np.trapezoid(1-u/Ue_,yg)/th[-1]);tw.append((D@u)[0]/sq)
    th=np.array(th);Hh=np.array(Hh);tw=np.array(tw);Ue_=Uef(X);dUe=dUef(X)
    dth=np.gradient(th,X,edge_order=2);lhs=dth+(2+Hh)*th*dUe/Ue_;rhs=tw/Ue_**2
    m=(X>0.05*sq)&(X<0.58*sq);rel=np.abs(lhs-rhs)[m]/np.abs(rhs)[m]
    print('NB=%d dx=%.2f: momentum-integral residual relative to wall-shear term: max %.2e, median %.2e (s/c 0.05..0.58)'%(NBx,dxx,rel.max(),np.median(rel)),flush=True)
