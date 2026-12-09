"""consistency: BL(Ue=1) numerical profiles + local LST + N integration vs the similarity-profile routine spatial.n_factor_blasius"""
import sys;sys.path.insert(0,'.');sys.path.insert(0,'airfoil')
import numpy as np,time
from ncurve import *
from blsolver import profiles as P
Re0=707.;x0=Re0/1.72078**2
bl=BL(Re0,lambda x:1.0+0*x,lambda x:0*x,xend=x0*(1600/Re0)**2,dx=2.0)
g=Grid(100,0,40,stretch=10);prof=P.blasius(ymax=40)
F=1.0e-4;om=F*Re0
Rs=np.linspace(Re0,1600,40);xs=x0*(Rs/Re0)**2
t=time.time();AL,N=n_curves(bl,xs,[om],Re0);print('time %.0fs'%(time.time()-t))
# similarity reference
al_ref=np.array([spatial.spatial_mode(g,prof,R,F*R,0.0) for R in Rs])   # at local Re R with its own freq F*R (same dimensional omega)
# local Re=R , nondimensional with delta*(x): omega_loc=om*(L0/delta*)... note spatial_mode with Re=R,omega=F*R uses delta* scaling
print('R     alpha_i(BL,L0 units)*delta*/L0  vs  alpha_i(similarity, delta* units)')
for i in range(0,40,6):
    s=np.sqrt(xs[i]/x0);print('%6.0f %.6e %.6e'%(Rs[i],AL[0,i].imag*s*1.0,al_ref[i].imag))
