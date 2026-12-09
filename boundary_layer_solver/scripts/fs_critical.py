import sys,numpy as np,warnings;warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, linear as Lin, Grid
g=Grid(110,0,40)
print("betaH   H      fpp0*dstar(wall shear)  Re_crit(delta*)  alpha_c")
out=[]
for b in (-0.15,-0.10,-0.05,0.0,0.1,0.3,1.0):
    p=P.falkner_skan(b,ymax=40)
    try:
        R,a=Lin.critical_reynolds(g,p,40,20000)
    except Exception as e:
        R,a=float('nan'),float('nan')
    print("%+.2f  %.4f  %.4f   %9.1f   %.4f"%(b,p.info['H'],p.info['wall_shear_per_dstar'],R,a),flush=True);out.append((b,p.info['H'],R,a))
