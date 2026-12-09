import sys, json, numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,'tool')
import wingblade as W
from blsolver.bl import BL
from blsolver.gortler_blade import MarchBL, march_blade, initial_vortex
cfg=json.load(open('tool/examples/mild_concave_wall.json'));w=cfg['concave_wall'];sq=np.sqrt(float(w['Re_c']))
Ue=W._fun(w['Ue'],'Ue');Rf=W._fun(w['R_over_c'],'R');s0,s1=0.004,float(w['s_end']);h=1e-4
Uef=lambda x:float(Ue(x/sq));dUef=lambda x:float((Ue(x/sq+h)-Ue(x/sq-h))/(2*h))/sq
bl=BL(sq,Uef,dUef,xend=s1*sq,dx=0.5,N=70,x0=s0*sq);m=MarchBL(bl,N=70);kf=lambda xi:-1.0/(sq*float(Rf(xi)))
for dxi in (0.002,0.001,0.0005):
    row=[]
    for lz in (0.004,0.016):
        lam=2*np.pi/(sq*lz)
        for (y0,p) in ((2.5,2),(1.5,2),(4.0,3)):
            xs,E,um,q=march_blade(m,sq,lam,kf,s0,s1,dxi,initial_vortex(m,lam,y0,p),every=1);a=np.log(np.sqrt(E))
            g=lambda u,v:a[np.argmin(abs(xs-v))]-a[np.argmin(abs(xs-u))];row+=[g(0.12,0.40),g(0.43,0.68)]
    print(dxi,' '.join('%.2f'%x for x in row),flush=True)
