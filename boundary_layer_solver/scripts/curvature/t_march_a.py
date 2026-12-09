import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np,time
from blsolver.gortler_march import *
m=March(N=70,ymax=40.0)
# (1) kappa=0, tiny lam: linear streak growth u_max ~ x (Libby-Fox/Luchini)
t=time.time()
xs,E,um,q=march(m,100.0,0.02,0.0,1.0,16.0,0.01,every=100)
print("kappa=0 lam=0.02: umax(xi)/umax(1):",[(round(a,1),round(b/um[0],2)) for a,b in zip(xs[::3],um[::3])],"%.0fs"%(time.time()-t))
print("local exponent d ln umax / d ln xi (late):",np.polyfit(np.log(xs[-4:]),np.log(um[-4:]),1)[0])
