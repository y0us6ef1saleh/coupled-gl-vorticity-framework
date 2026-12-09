import sys,numpy as np,warnings;warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, spatial as Sp, Grid
from scipy.optimize import brentq
bl=P.blasius(ymax=40);g=Grid(100,0,30)
F=1.0e-4
ai=lambda R:Sp.spatial_mode(g,bl,R,F*R,0.0).imag
Rs=np.array([300,400,500,600,700,800,1000,1200,1500,1800,2200,2600]);v=[ai(R) for R in Rs];print([ "%d:%.2e"%(r,x) for r,x in zip(Rs,v)])
i1=[i for i in range(len(Rs)-1) if v[i]>0>v[i+1]][0];R1=brentq(ai,Rs[i1],Rs[i1+1],xtol=0.1)
i2=[i for i in range(len(Rs)-1) if v[i]<0<v[i+1]][0];R2=brentq(ai,Rs[i2],Rs[i2+1],xtol=0.5)
print("F=%.1e: branch I Re=%.1f  branch II Re=%.1f"%(F,R1,R2))
R,N,a=Sp.n_factor_blasius(g,bl,F,R1+0.5,R2-0.5,nR=60)
print("max N = %.2f at Re=%.0f (Re_x=%.3e)"%(N.max(),R[N.argmax()],(R[N.argmax()]/1.72078)**2))
for r in (600,800,1000,1200,1500):
    print(r,"N=%.2f"%np.interp(r,R,N))
