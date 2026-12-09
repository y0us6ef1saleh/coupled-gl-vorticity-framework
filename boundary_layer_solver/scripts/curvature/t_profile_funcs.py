import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import March,local_gamma
from blsolver.gortler import spatial_gamma,neutral_G2_profile
m=March(N=70,ymax=40.0);Re0=100.0;lam=0.5;kap=-6.0/Re0**2
U,U1=m.base(1.0,Re0)[0],m.base(1.0,Re0)[1]
print("local_gamma (March, L units) =",local_gamma(m,Re0,lam,kap,1.0).real," spatial_gamma(profile) =",spatial_gamma(m.y,m.D,U,U1,Re0,lam,kap))
# neutral with and without rotation (Rh=Re^2*rot, here compare to the temporal solver in t_march_fsrot: Re=1,lam=0.5: 1.99094)
print("neutral G^2 (Re=1e3, no rot, lam=0.5):",neutral_G2_profile(m.y,m.D,U,U1,0.5,0.0)," expected 1.99094")
print("neutral G^2 with Rh=+1 (lam=0.5):",neutral_G2_profile(m.y,m.D,U,U1,0.5,1.0)," (Re=1e3; destabilising sign -> lower)")
