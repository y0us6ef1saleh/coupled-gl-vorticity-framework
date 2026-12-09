"""Grid convergence of the non-similar blade march: N (march grid), BL dx_L, march dxi. Output: ln gain s=0.12->0.40 and 0.43->0.80 for lz/c=0.004,0.016."""
import sys, json, numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,'tool')
import wingblade as W
from blsolver.bl import BL
from blsolver.gortler_blade import MarchBL, march_blade, initial_vortex
cfg=json.load(open('tool/examples/blade_pressure_side.json'));w=cfg['concave_wall'];sq=np.sqrt(float(w['Re_c']))
Ue=W._fun(w['Ue'],'Ue');Rf=W._fun(w['R_over_c'],'R');s0,s1=0.004,0.9;h=1e-4
Uef=lambda x:float(Ue(x/sq));dUef=lambda x:float((Ue(x/sq+h)-Ue(x/sq-h))/(2*h))/sq
def run(Nb,dxb,Nm,dxi):
    bl=BL(sq,Uef,dUef,xend=s1*sq,dx=dxb,N=Nb,x0=s0*sq);m=MarchBL(bl,N=Nm);kf=lambda xi:-1.0/(sq*float(Rf(xi)));o=[]
    for lz in (0.004,0.016):
        lam=2*np.pi/(sq*lz);xs,E,um,q=march_blade(m,sq,lam,kf,s0,s1,dxi,initial_vortex(m,lam),every=1);a=np.log(np.sqrt(E))
        g=lambda p,q_:a[np.argmin(abs(xs-q_))]-a[np.argmin(abs(xs-p))];o+=[g(0.12,0.40),g(0.43,0.80)]
    return o
for cfg_ in [(70,0.5,70,0.0005)]:
    print(cfg_,' '.join('%.3f'%x for x in run(*cfg_)),flush=True)
