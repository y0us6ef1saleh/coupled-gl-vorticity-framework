import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import March
from blsolver.gortler import sigma_max,spurious
from scipy.optimize import brentq
m=March(N=70,ymax=40.0)
# temporal reference in the same units (L=sqrt(nu x/U); profile f'(y/L)), delta*=1.7208 L
U=m.base(1.0,1.0)[0];U1=m.base(1.0,1.0)[1]
for lam in (0.3,0.5,1.0,2.0):
    ex=spurious(m.y,m.D,U,U1,lam,1.0)
    gt=brentq(lambda g2: sigma_max(m.y,m.D,U,U1,lam,1.0,-g2,exclude=ex)[0].real,1e-3,1e6,xtol=1e-9)
    print("lam_L=%.2f  temporal G_L^2=%.4f   spatial-operator neutral G_L^2=%s"%(lam,gt,m.neutral_parallel(lam)))
