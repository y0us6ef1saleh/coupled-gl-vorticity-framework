import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import *
from blsolver.gortler import sigma_max,spurious
from scipy.optimize import brentq
# (1) FS base (m=0 must reproduce the original Blasius base; Falkner-Skan m=0.3 neutral G vs temporal solver on the same profile, with rotation)
m=March(N=70,ymax=40.0);b0=m.base(1.0,100.0);m.fsm=0.0;b1=m.base(1.0,100.0)
print("FS(m=0) vs Blasius base, eta scaling differs by sqrt2 (xi,L definition): max|U(FS)-U(Bl)| at matching y:",)
# profiles are different length-scale conventions; compare via delta* instead
dstar=lambda U:np.trapezoid((1-U)[::-1],m.y[::-1]);print("  delta*(Blasius,L)=%.4f (1.7208)  delta*(FS m=0)=%.4f (1.2168*sqrt2=%.4f)"%(dstar(b0[0]),dstar(b1[0]),1.2168*2**0.5))
for fsm in (0.0,0.3):
  for rot in (0.0,1e-3):
    m.fsm=fsm;m.rot=rot;U,U1=m.base(1.0,1.0)[0],m.base(1.0,1.0)[1]
    for lam in (0.5,1.0):
        ex=spurious(m.y,m.D,U,U1,lam,1.0)
        # temporal solver with rot at Re=1 scaling needs Coriolis term: sigma_max(rot=...)
        gt=brentq(lambda g2: sigma_max(m.y,m.D,U,U1,lam,1.0,-g2,rot=rot,exclude=ex)[0].real,1e-3,1e6,xtol=1e-9)
        print("m=%.1f rot=%.0e lam=%.1f  temporal G^2=%.5f  march-operator neutral G^2=%.5f"%(fsm,rot,lam,gt,m.neutral_parallel(lam)))
