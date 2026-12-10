"""Stage 1: 2-D airfoil, e^N transition prediction.  usage: run_airfoil.py code alpha Rec tag [N_BL] [nfreq]
panel method -> Ue(s) (upper surface) -> BL march (L0=c/sqrt(Rec), Re0=sqrt(Rec)) -> local LST on BL profiles -> N(x;omega), envelope."""
import sys,time,pickle;sys.path.insert(0,'.');sys.path.insert(0,'airfoil')
import numpy as np
from scipy.interpolate import UnivariateSpline,CubicSpline
from panel import naca4,solve,geom
from blsolver.bl import BL
from blsolver import spatial,Grid
import ncurve
code=sys.argv[1];aoa=float(sys.argv[2]);Rec=float(sys.argv[3]);tag=sys.argv[4];NB=int(sys.argv[5]) if len(sys.argv)>5 else 80;nf=int(sys.argv[6]) if len(sys.argv)>6 else 10
UEMODE=str(code).startswith('ue:')
CPMODE=str(code).startswith('cp:')
if UEMODE:
    # code = 'ue:<csv>' : surface-speed table (columns s_over_c, Ue_over_Uref; s = arc length from the stagnation point / chord) -> BL march + LST + N.
    d=np.genfromtxt(str(code)[3:],delimiter=',',names=True);s=np.asarray(d['s_over_c'],float);Ue=np.asarray(d['Ue_over_Uref'],float)
    X=Y=np.zeros(1);r=dict(gamma=float('nan'));XCS=None
    spl=UnivariateSpline(s,Ue,s=len(s)*(2e-3)**2,k=4)
elif CPMODE:
    # code = 'cp:<csv>[:arc]' : upper-surface Cp(x/c) table (airfoil Cp, normal-plane definition) -> Ue/Un = sqrt(1-Cp); arc: 'x' (s=x) or 'n0015' (s from NACA 0015 thickness, symmetric)
    parts=str(code)[3:].rsplit(':',1);csv_path=parts[0] if len(parts)==1 or parts[1] not in ('x','n0015') else parts[0];arc=parts[1] if len(parts)==2 and parts[1] in ('x','n0015') else 'x'
    d=np.genfromtxt(csv_path,delimiter=',',names=True);xc=d['x_over_c'];cp=d['Cp_upper']
    if arc=='n0015':
        xx=np.linspace(0,1,4001);yt=5*0.15*(0.2969*np.sqrt(xx)-0.126*xx-0.3516*xx**2+0.2843*xx**3-0.1036*xx**4);S_=np.r_[0,np.cumsum(np.hypot(np.diff(xx),np.diff(yt)))];sx=np.interp(xc,xx,S_)
    else: sx=xc.copy()
    Ue_t=np.sqrt(np.maximum(1-cp,1e-6));s1=sx[0]
    import os;_f=np.linspace(0.25,0.75,3);_rise=np.sin(0.5*np.pi*_f) if os.environ.get('LERISE','sin')=='sin' else np.sqrt(_f)
    sg=np.r_[0,s1*_f,sx];Ug=np.r_[0,Ue_t[0]*_rise,Ue_t]   # LE rise: 'sin' (default) or 'sqrt'   # sinusoidal rise from the stagnation point to the first data point
    s=sg;Ue=Ug;X=Y=np.zeros(1);r=dict(gamma=float('nan'));XCS=None
    spl=UnivariateSpline(s,Ue,s=len(s)*(3e-3)**2,k=4)
else:
    X,Y=geom(code,n=400);r=solve(X,Y,aoa)
    Vt=r['Vt'];i0=np.where(Vt>0)[0][0]
    l=r['l'];Sn=np.r_[0,np.cumsum(l)];Sm=0.5*(Sn[1:]+Sn[:-1])
    f=Vt[i0-1]/(Vt[i0-1]-Vt[i0]);Sst=Sm[i0-1]+f*(Sm[i0]-Sm[i0-1])
    s=np.r_[0,Sm[i0:]-Sst];Ue=np.r_[0,Vt[i0:]]
    Xm=0.5*(X[:-1]+X[1:]);xst=Xm[i0-1]+f*(Xm[i0]-Xm[i0-1]);XCS=np.r_[xst,Xm[i0:]]   # v44: x/c of each s node (saved in the pickle for the tool)
    spl=UnivariateSpline(s,Ue,s=len(s)*(2e-4)**2,k=4)
sq=np.sqrt(Rec);Uef=lambda x:spl(x/sq);dUef=lambda x:spl.derivative()(x/sq)/sq
mode=sys.argv[8] if len(sys.argv)>8 else 'direct';x0=0.004*sq;xend=0.97*sq
print('panels:',len(X)-1 if not (CPMODE or UEMODE) else 'Cp/Ue table',' Ue max %.4f at s/c=%.3f'%(Ue.max(),s[Ue.argmax()]),' Cl-ish gamma %.4f'%r['gamma'],flush=True)
t=time.time();bl=BL(sq,Uef,dUef,xend=xend,dx=float(sys.argv[9]) if len(sys.argv)>9 else 0.5,N=NB,x0=x0);print('BL march %.0fs'%(time.time()-t))
D=bl.grid.D;tau=np.array([(D@u)[0] for u in bl.Us]);xs_bl=np.array(bl.xs);U_=np.array(bl.Us)
# shape factor
def thetas(u,Ue_,y):
    return np.trapezoid(u/Ue_*(1-u/Ue_),y),np.trapezoid(1-u/Ue_,y)
yg=bl.grid.y;Hs=np.array([ (lambda t,d:d/t)(*thetas(u,Uef(x),yg)) for x,u in zip(xs_bl,U_)])
print('min wall shear %.3e at s/c=%.3f; H max %.3f at s/c=%.3f'%(tau.min(),xs_bl[tau.argmin()]/sq,Hs.max(),xs_bl[Hs.argmax()]/sq))
sep=np.where(tau<=0)[0];print('laminar separation (tau<=0) at s/c =',(xs_bl[sep[0]]/sq if len(sep) else None))
if mode=='plateau' and len(sep):
    xcut=0.97*xs_bl[sep[0]];Ue0=float(Uef(xcut));print('PLATEAU model: Ue frozen at s/c=%.4f (0.97 of separation), value %.4f'%(xcut/sq,Ue0))
    Uef2=lambda x:np.where(x<xcut,Uef(np.minimum(x,xcut)),Ue0);dUef2=lambda x:np.where(x<xcut,dUef(np.minimum(x,xcut)),0.0)
    bl=BL(sq,Uef2,dUef2,xend=xend,dx=float(sys.argv[9]) if len(sys.argv)>9 else 0.5,N=NB,x0=x0);tau=np.array([(D@u)[0] for u in bl.Us]);xs_bl=np.array(bl.xs);U_=np.array(bl.Us)
    Hs=np.array([ (lambda t,d:d/t)(*thetas(u,Uef2(x),yg)) for x,u in zip(xs_bl,U_)]);sep=np.where(tau<=0)[0]
    print('after plateau: min tau %.3e, H max %.3f, tau<=0 at %s'%(tau.min(),Hs.max(),(xs_bl[sep[0]]/sq if len(sep) else None)))
last=len(xs_bl)-1 if not len(sep) else sep[0]-1
xs=np.linspace(0.02*sq,xs_bl[last]*0.999,int(sys.argv[7]) if len(sys.argv)>7 else 60)
# frequency range: omega in L0 units, log-spaced
oms=np.geomspace(0.03,0.30,nf)
t=time.time();AL,N=ncurve.n_curves(bl,xs,oms,sq,verbose=False);print('LST %.0fs'%(time.time()-t),flush=True)
env=N.max(0);ifreq=N.argmax(0)
for Nc in (5,7,9,11):
    j=np.where(env>=Nc)[0];print('N=%d reached at s/c = %s'%(Nc,('%.4f'%(xs[j[0]]/sq) if len(j) else 'not reached (max N %.2f at s/c=%.3f)'%(env.max(),xs[-1]/sq))))
pickle.dump(dict(xs=xs,oms=oms,AL=AL,N=N,env=env,sq=sq,s=s,Ue=Ue,tau=tau,xbl=xs_bl,H=Hs,Rec=Rec,code=code,aoa=aoa,gamma=r['gamma'],xc_s=(None if XCS is None else dict(s=s,x=XCS))),open('airfoil_%s.pkl'%tag,'wb'))
