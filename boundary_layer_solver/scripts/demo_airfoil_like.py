"""Airfoil-like non-similar demo: Ue accelerates then decelerates; LPSE on the numerical BL base; N-factor vs Blasius.  Also BL dx-convergence."""
import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver.bl import BL, LPSE_BL
from blsolver.pse import LPSE
from blsolver import spatial, profiles as P, Grid
R0=758.;x0=R0/1.72078**2;xe=900.
def Ue(x): return 1+0.03*(1-np.exp(-(x-x0)/120))-0.025*0.5*(1+np.tanh((x-560)/120))+0.025*0.5*(1+np.tanh((x0-560)/120))
def dUe(x,h=1e-4): return (Ue(x+h)-Ue(x-h))/(2*h)
b1=BL(R0,Ue,dUe,xend=xe,dx=1.0);b2=BL(R0,Ue,dUe,xend=xe,dx=0.5)
for x in (400.,600.,850.): 
    a,b=b1.at(x),b2.at(x);print('BL dx 1 vs 0.5 at x=%g: U %.1e V %.1e Ux %.1e Vx %.1e'%(x,*[abs(a[k]-b[k]).max() for k in ('U','V','Ux','Vx')]))
tau=np.array([(b2.grid.D@u)[0] for u in b2.Us]);print('min wall shear',tau.min(),'at x',b2.xs[int(tau.argmin())],' Ue range',Ue(x0),Ue(xe),' m_local at x0 %.4f'%b2.m0)
Ue_end=Ue(xe)
g=Grid(100,0,40,stretch=10);prof=P.blasius(ymax=40)
for F in (0.8e-4,1.0e-4,1.3e-4):
    row=[]
    for name,L in (('Blasius',LPSE(R0,F=F,N=100,stretch=10.0)),('airfoil-like',LPSE_BL(b2,F=F,stretch=10.0,ymax=40.0))):
        al=spatial.spatial_mode(g,prof,R0,F*R0,0.0);a,q=L.init_local(al)
        xend=min(xe-5,L.x0*(1500/R0)**2);X,AL,Q,its=L.march(xend,4.0,q,a);A=np.array([L.umax(qq) for qq in Q]);Re=R0*np.sqrt(X/L.x0)
        N=np.log(A/A[0])-np.cumsum(np.r_[0,0.5*(AL.imag[1:]+AL.imag[:-1])*np.diff(X)])
        row.append((name,Re,N,AL))
    for name,Re,N,AL in row:
        i=np.argmax(N);print('F=%g %-12s: N(x_end=%.0f Re_eq)=%.3f, N max %.3f at x-index (Re_eq %.0f), alpha_i sign change at Re_eq %s'%(F,name,Re[-1],N[-1],N[i],Re[i],('%.0f'%Re[np.where(AL.imag>0)[0][0]] if (AL.imag>0).any() else 'none')))
