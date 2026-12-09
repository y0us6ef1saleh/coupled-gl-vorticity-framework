import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np
from blsolver.gortler_march import *
Re0=100.0;lam=0.5;kap=-6.0/Re0**2
for N_,nm,dxi,nz in [(60,3,0.04,12),(60,5,0.04,16),(60,5,0.02,16),(90,5,0.04,16)]:
    m=March(N=N_,ymax=40.0);m.frozen=True
    xs,A1,U0,U2,Q=march_nl(m,Re0,lam,kap,1.0,41.0,dxi,2e-4,nm=nm,nz=nz,every=int(round(1.0/dxi)))
    print("N=%d nm=%d nz=%d dxi=%.3f: A1 max over run %.4f, A1(xi=41)=%.4f, u0=%.4f"%(N_,nm,nz,dxi,A1.max(),A1[-1],U0[-1]),flush=True)
