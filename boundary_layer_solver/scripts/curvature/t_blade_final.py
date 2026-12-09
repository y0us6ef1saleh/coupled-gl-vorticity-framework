"""Final converged marched gains for the blade example, all four wavelengths, Richardson extrapolation in dxi (first order), vs local frozen N_G from the tool result."""
import sys, json, numpy as np; sys.path.insert(0,'.'); sys.path.insert(0,'tool')
import wingblade as W
from blsolver.bl import BL
from blsolver.gortler_blade import MarchBL, march_blade, initial_vortex
cfg=json.load(open('tool/examples/blade_pressure_side.json'));w=cfg['concave_wall'];sq=np.sqrt(float(w['Re_c']))
Ue=W._fun(w['Ue'],'Ue');Rf=W._fun(w['R_over_c'],'R');s0,s1=0.004,0.9;h=1e-4
Uef=lambda x:float(Ue(x/sq));dUef=lambda x:float((Ue(x/sq+h)-Ue(x/sq-h))/(2*h))/sq
bl=BL(sq,Uef,dUef,xend=s1*sq,dx=0.5,N=70,x0=s0*sq);m=MarchBL(bl,N=70);kf=lambda xi:-1.0/(sq*float(Rf(xi)))
res=json.load(open(sys.argv[1]));st=res['stations'];s=np.array([x['s'] for x in st]);ds=np.array([x['delta_star_over_c'] for x in st])
for k,lz in enumerate(res['lambda_z_over_c']):
    lam=2*np.pi/(sq*lz);out={}
    for dxi in (0.001,0.0005):
        xs,E,um,q=march_blade(m,sq,lam,kf,s0,s1,dxi,initial_vortex(m,lam),every=1);a=np.log(np.sqrt(E));out[dxi]=(xs,a)
    g=np.array([max(x['lam'][k][3],0) if x['lam'][k][3]==x['lam'][k][3] else 0 for x in st])/ds
    for (p,q_) in ((0.12,0.40),(0.43,0.80)):
        v={d:o[1][np.argmin(abs(o[0]-q_))]-o[1][np.argmin(abs(o[0]-p))] for d,o in out.items()};R=2*v[0.0005]-v[0.001]
        sel=(s>=p)&(s<=q_);Nl=np.trapezoid(g[sel],s[sel])
        print('lz/c=%.3f s %.2f-%.2f: dxi=0.001 %.3f  0.0005 %.3f  Richardson %.3f | local N_G(s %.2f-%.2f) %.3f | marched/local %.3f'%(lz,p,q_,v[0.001],v[0.0005],R,s[sel][0],s[sel][-1],Nl,R/Nl),flush=True)
