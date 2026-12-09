"""[run_swept.py derived from run_airfoil.py] Stage 2: infinite swept wing, stationary crossflow N(beta).  usage: run_swept.py code alpha Rec sweep_deg tag [NB] [nbeta] [nst] 
OLD: Stage 1: 2-D airfoil, e^N transition prediction.  usage: run_airfoil.py code alpha Rec tag [N_BL] [nfreq]
panel method -> Ue(s) (upper surface) -> BL march (L0=c/sqrt(Rec), Re0=sqrt(Rec)) -> local LST on BL profiles -> N(x;omega), envelope."""
import sys,time,pickle,os;sys.path.insert(0,'.');sys.path.insert(0,'airfoil')
import numpy as np
from scipy.interpolate import UnivariateSpline,CubicSpline
from panel import naca4,solve,geom
from blsolver.bl import BL
from blsolver import spatial,Grid
import ncurve
code=sys.argv[1];aoa=float(sys.argv[2]);Rec=float(sys.argv[3]);sweep=float(sys.argv[4]);tag=sys.argv[5];NB=int(sys.argv[6]) if len(sys.argv)>6 else 70;nf=int(sys.argv[7]) if len(sys.argv)>7 else 10
CPMODE=str(code).startswith('cp:')
if CPMODE:
    # code = 'cp:<csv>[:arc]' : upper-surface Cp(x/c) table (airfoil Cp, normal-plane definition) -> Ue/Un = sqrt(1-Cp); arc: 'x' (s=x) or 'n0015' (s from NACA 0015 thickness, symmetric)
    parts=str(code)[3:].rsplit(':',1);csv_path=parts[0] if len(parts)==1 or parts[1] not in ('x','n0015','real') else parts[0];arc=parts[1] if len(parts)==2 and parts[1] in ('x','n0015','real') else 'x'
    d=np.genfromtxt(csv_path,delimiter=',',names=True);xc=d['x_over_c'];cp=d['Cp_upper']
    if arc=='n0015':
        xx=np.linspace(0,1,4001);yt=5*0.15*(0.2969*np.sqrt(xx)-0.126*xx-0.3516*xx**2+0.2843*xx**3-0.1036*xx**4);S_=np.r_[0,np.cumsum(np.hypot(np.diff(xx),np.diff(yt)))];sx=np.interp(xc,xx,S_)
    elif arc=='real':   # arclength along the real upper surface (env COORDS = Selig/Lednicer file) from the stagnation point at x/c = env STAGX
        from panel import load_coords
        Xc,Yc=load_coords(os.environ['COORDS']);iLE=int(np.argmin(Xc));Xu,Yu=Xc[iLE:],Yc[iLE:];Su=np.r_[0,np.cumsum(np.hypot(np.diff(Xu),np.diff(Yu)))]
        sx=np.interp(xc,Xu,Su)-np.interp(float(os.environ.get('STAGX','0.0039')),Xu,Su)
    else: sx=xc.copy()
    Ue_t=np.sqrt(np.maximum(1-cp,1e-6));s1=sx[0]
    import os;_f=np.linspace(0.25,0.75,3);_rise=np.sin(0.5*np.pi*_f) if os.environ.get('LERISE','sin')=='sin' else np.sqrt(_f)
    sg=np.r_[0,s1*_f,sx];Ug=np.r_[0,Ue_t[0]*_rise,Ue_t]   # LE rise: 'sin' (default) or 'sqrt'   # sinusoidal rise from the stagnation point to the first data point
    s=sg;Ue=Ug;X=Y=np.zeros(1);r=dict(gamma=float('nan'))
    spl=UnivariateSpline(s,Ue,s=len(s)*(3e-3)**2,k=4)
else:
    X,Y=geom(code,n=400);r=solve(X,Y,aoa)
if not CPMODE:
    Vt=r['Vt'];i0=np.where(Vt>0)[0][0]
    l=r['l'];Sn=np.r_[0,np.cumsum(l)];Sm=0.5*(Sn[1:]+Sn[:-1])
    f=Vt[i0-1]/(Vt[i0-1]-Vt[i0]);Sst=Sm[i0-1]+f*(Sm[i0]-Sm[i0-1])
    s=np.r_[0,Sm[i0:]-Sst];Ue=np.r_[0,Vt[i0:]]
    spl=UnivariateSpline(s,Ue,s=len(s)*(2e-4)**2,k=4)
sq=np.sqrt(Rec);Uef=lambda x:spl(x/sq);dUef=lambda x:spl.derivative()(x/sq)/sq
mode='direct';x0=0.004*sq;xend=0.97*sq
print('panels:',len(X)-1 if not CPMODE else 'Cp table',' Ue max %.4f at s/c=%.3f'%(Ue.max(),s[Ue.argmax()]),' Cl-ish gamma %.4f'%r['gamma'],flush=True)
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

from blsolver.swept import march_W
from blsolver import lst3d
We=np.tan(np.radians(sweep));Ws=march_W(bl,We)
import os;XC=float(os.environ.get('XCUT','0.55'));xcut=XC*sq
xs=np.linspace(0.01*sq,xcut,int(sys.argv[8]) if len(sys.argv)>8 else 45);g=bl.grid
def prof_at(x):
    i=np.searchsorted(bl.xs,x);i=min(max(i,1),len(bl.xs)-1);w=(x-bl.xs[i-1])/(bl.xs[i]-bl.xs[i-1])
    U=(1-w)*bl.Us[i-1]+w*bl.Us[i];W=(1-w)*Ws[i-1]+w*Ws[i];return U,W
def localised(al,A,nb,y,thr=0.02):
    """null vector of P(alpha)=sum A_p alpha^p; True if |v| in the outer region (y>12) is < thr of its maximum (BL-confined mode, not a free-stream/box mode)"""
    P=sum(A[p]*al**p for p in range(5));vh=np.linalg.svd(P,compute_uv=True)[2];v=np.abs(vh[-1].conj()[:nb])
    return v[y>12].max()<thr*v.max()
def sel(w,beta,guess,A):
    w=w[(w.imag>-0.3*beta)&(abs(w.imag)<0.5)]
    if guess is not None and np.isfinite(guess):
        w=w[np.argsort(abs(w-guess))[:6]]
        for a_ in w:
            if abs(a_-guess)<0.6*abs(guess)+0.02 and localised(a_,A,g.N+1,g.y): return a_
        # fallback (v37): looser localisation threshold, wider tolerance, nearest to the guess
        for a_ in w:
            if abs(a_-guess)<1.0*abs(guess)+0.05 and localised(a_,A,g.N+1,g.y,thr=0.2): return a_
        return np.nan+0j
    w=w[w.imag<0.05];w=w[np.argsort(w.imag)]
    for a_ in w[:12]:
        if localised(a_,A,g.N+1,g.y): return a_
    return np.nan+0j
betas=np.geomspace(float(os.environ.get('BMIN','0.04')),float(os.environ.get('BMAX','2.0')),nf);AL=np.full((nf,len(xs)),np.nan+0j)
for ib,be in enumerate(betas):
    g0=None;miss=0
    for ix,x in enumerate(xs):
        U,W=prof_at(x);U1=g.D@U;U2=g.D@U1;W1=g.D@W;W2=g.D@W1
        pr=lambda y:(U,U1,U2,W,W1,W2);w=lst3d.spatial_eigs(g,pr,sq,0.0,be);a=sel(w,be,g0,lst3d.polynomial_matrices(g,pr,sq,0.0,be));AL[ib,ix]=a
        if np.isfinite(a): g0=a;miss=0
        else:
            miss+=1
            if miss>3: g0=None   # keep last good guess for 3 stations before restarting
N=np.zeros(AL.shape)
for ib in range(nf):
    gr=-AL[ib].imag;acc=0.0;st=False
    for ix in range(1,len(xs)):
        if np.isfinite(gr[ix]) and np.isfinite(gr[ix-1]) and (gr[ix]>0 or st): st=True;acc+=0.5*(gr[ix]+gr[ix-1])*(xs[ix]-xs[ix-1])
        N[ib,ix]=max(acc,0)
env=N.max(0)
print('Cross-flow (stationary, omega=0) N envelope over beta; sweep %.0f deg, We=%.3f'%(sweep,We))
for xx in (0.05,0.1,0.15,0.2,0.3,0.4,0.5):
    i=np.argmin(abs(xs/sq-xx));print(' s/c=%.2f  N_CF=%.2f  best beta=%.3f (lambda_z=%.1f L0 = %.4f c)  alpha=%s'%(xs[i]/sq,env[i],betas[N[:,i].argmax()],2*np.pi/betas[N[:,i].argmax()],2*np.pi/betas[N[:,i].argmax()]/sq,AL[N[:,i].argmax(),i]))
for Nc in (3,6,9):
    j=np.where(env>=Nc)[0];print('N_CF=%d at s/c = %s'%(Nc,('%.4f'%(np.interp(Nc,[env[j[0]-1],env[j[0]]],[xs[j[0]-1],xs[j[0]]])/sq) if len(j) and j[0]>0 else 'not reached (max %.2f)'%env.max())))
pickle.dump(dict(xs=xs,betas=betas,AL=AL,N=N,env=env,sq=sq,sweep=sweep,Rec=Rec,code=code,aoa=aoa),open('swept_%s.pkl'%tag,'wb'))
