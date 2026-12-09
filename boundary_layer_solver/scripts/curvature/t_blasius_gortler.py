import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np, pickle
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from blsolver.bl import fs_profile
from blsolver.gortler import cheb, sigma_max, spurious
sol=fs_profile(0.0,emax=60.0); eg=np.linspace(0,60,12001); f,fp,fpp=sol.sol(eg)[:3]; c=np.trapezoid(1-fp,eg)
def setup(N,ymax,a=4.0):
    D1,x=cheb(N); b=1+2*a/ymax; y=a*(1+x)/(b-x); yx=a*(b+1)/(b-x)**2; D=np.diag(1/yx)@D1
    e=np.minimum(c*y,59.9); U=np.interp(e,eg,fp); U1=c*np.interp(e,eg,fpp); return y,D,U,U1
def Gc(lam,N=100,ymax=40.0):
    y,D,U,U1=setup(N,ymax)
    ex=spurious(y,D,U,U1,lam,1.0)
    s=lambda G2: sigma_max(y,D,U,U1,lam,1.0,-G2,exclude=ex)[0].real   # concave wall: kap=-L/R
    return brentq(s,1e-3,1e6,xtol=1e-8*1)
if __name__=="__main__":
    th=1/ (c*0+1)  # placeholder
    H=2.5911   # shape factor-independent: delta*/theta for Blasius
    out=[]
    for lam in [0.05,0.1,0.2,0.3,0.4,0.6,0.8,1.0,1.5,2.0]:
        g2=Gc(lam); Gth=np.sqrt(g2)/H**1.5; out.append((lam,lam/H,np.sqrt(g2),Gth)); print("lam_d*=%.3f lam_th=%.4f G_d*=%.4f G_theta=%.4f"%out[-1])
    # convergence for the minimum region
    for N,ym in [(80,40),(120,40),(120,60)]:
        print(N,ym,[round(np.sqrt(Gc(l,N,ym))/H**1.5,5) for l in (0.3,0.6)])
    pickle.dump(out,open('/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver/curv/blasius_gortler.pkl','wb'))
