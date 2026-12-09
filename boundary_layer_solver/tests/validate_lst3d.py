"""Independent checks of lst3d (W(y) in the v-eta spatial eigenproblem)."""
import sys;sys.path.insert(0,'.');import numpy as np
from blsolver import Grid, profiles as P, spatial as Sp, lst3d as L3, linear as Lin
g=Grid(80,0,40,stretch=10);prof=P.blasius(ymax=40);Re=800.;ok=True
Uf=lambda y:prof(y)
# T1: W=0 reproduces spatial.py
om=0.07;beta=0.05
p3=lambda y:(*prof(y),0*y,0*y,0*y)
w2=np.sort_complex(Sp.spatial_eigs(g,prof,Re,om,beta));w3=np.sort_complex(L3.spatial_eigs(g,p3,Re,om,beta))
a2=Sp.spatial_mode(g,prof,Re,om,beta);a3=w3[np.argmin(abs(w3-a2))]
print('T1 W=0: alpha(spatial.py)=%s  alpha(lst3d)=%s  |diff|=%.1e'%(a2,a3,abs(a2-a3)));ok&=abs(a2-a3)<1e-9
# T2: constant W = c  <=>  omega -> omega - beta c (exact Galilean shift)
c=0.3;pc=lambda y:(*prof(y),c+0*y,0*y,0*y)
a_c=L3.spatial_eigs(g,pc,Re,om+beta*c,beta);a_ref=L3.spatial_eigs(g,p3,Re,om,beta)
d=abs(a_c-a2).min();print('T2 constant W=%.1f: mode found at |diff|=%.1e from the W=0 mode (omega shifted by beta*W)'%(c,d));ok&=d<1e-8
# T3: collateral profile W = t U  <=> 2-D OS with k=sqrt(a^2+b^2), U_eff=(aU+bW)/k.  Take real (a0,b0), get omega from 2-D temporal code, check a0 appears as a spatial eigenvalue
t=0.7;a0,b0=0.25,0.12;k=np.hypot(a0,b0)
Ueff=lambda y:((a0+b0*t)*prof(y)[0]/k,(a0+b0*t)*prof(y)[1]/k,(a0+b0*t)*prof(y)[2]/k)
lam,_=Lin.most_unstable(g,Ueff,Re,k,0.0,crange=(0.05,0.98));omc=1j*lam
pcol=lambda y:(prof(y)[0],prof(y)[1],prof(y)[2],t*prof(y)[0],t*prof(y)[1],t*prof(y)[2])
w=L3.spatial_eigs(g,pcol,Re,omc,b0);d=abs(w-a0).min()
print('T3 collateral W=0.7U: temporal omega(2-D OS, Ueff)=%s ; alpha0=%.3f recovered from the 3-D spatial problem with |diff|=%.1e'%(omc,a0,d));ok&=d<1e-6
print('ALL PASS' if ok else 'FAILED')
