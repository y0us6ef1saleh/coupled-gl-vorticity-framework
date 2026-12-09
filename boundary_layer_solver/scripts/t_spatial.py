import sys,numpy as np,warnings;warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, linear as Lin, spatial as Sp, Grid
bl=P.blasius(ymax=40);g=Grid(100,0,30)
# neutral consistency: temporal neutral point -> spatial alpha_i = 0
Rc,ac=Lin.critical_reynolds(g,bl,450,650)
lam=Lin.most_unstable(g,bl,Rc,ac)[0];om=(1j*lam).real
al=Sp.spatial_mode(g,bl,Rc,om,0.0)
print("neutral: Re=%.3f alpha_t=%.5f omega=%.5f | spatial alpha=%.5f %+.2e i"%(Rc,ac,om,al.real,al.imag))
# Gaster at Re=1000
for Re,a in ((1000,0.25),(1000,0.2676),(800,0.3),(1500,0.2)):
    w=Sp.temporal_omega(g,bl,Re,a);cg=Sp.group_velocity(g,bl,Re,a);gu=Sp.gaster_guess(g,bl,Re,w.real)
    ex=Sp.spatial_mode(g,bl,Re,w.real,0.0,gu)
    print("Re=%d a_t=%.4f: omega=%.5f cg=%.4f | Gaster alpha_i=%.4e exact spatial alpha=%.5f %+.4e i | rel diff alpha_i %.1f%%"%(Re,a,w.real,cg,gu.imag,ex.real,ex.imag,100*(gu.imag/ex.imag-1)))
