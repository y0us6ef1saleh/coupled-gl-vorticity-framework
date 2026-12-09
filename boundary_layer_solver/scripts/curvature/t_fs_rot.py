import sys; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
import numpy as np, pickle
from scipy.optimize import brentq, minimize_scalar
from blsolver.bl import fs_profile
from blsolver.gortler import cheb, sigma_max, spurious
def prof(m,N=120,ymax=60.0,a=4.0):
    sol=fs_profile(m,emax=60.0); eg=np.linspace(0,60,12001); f,fp,fpp=sol.sol(eg)[:3]; c=np.trapezoid(1-fp,eg)
    th=np.trapezoid(fp*(1-fp),eg)/c   # theta/delta*
    D1,x=cheb(N); b=1+2*a/ymax; y=a*(1+x)/(b-x); yx=a*(b+1)/(b-x)**2; D=np.diag(1/yx)@D1
    e=np.minimum(c*y,59.9); return y,D,np.interp(e,eg,fp),c*np.interp(e,eg,fpp),th
def Gc(P,lam,Rh=0.0,Re=1000.0):
    y,D,U,U1,th=P; ex=spurious(y,D,U,U1,lam,Re)
    s=lambda G2: sigma_max(y,D,U,U1,lam,Re,-G2/Re**2,rot=Rh/Re**2,exclude=ex)[0].real
    return brentq(s,1e-3,1e5,xtol=1e-7)
def Gtheta_min(P,Rh=0.0):
    th=P[4]; r=minimize_scalar(lambda l: Gc(P,l,Rh),bounds=(0.15,0.6),method='bounded',options={'xatol':1e-3})
    return np.sqrt(r.fun)*th**1.5, r.x, th
if __name__=="__main__":
    out={}
    for m in (-0.05,0.0,0.1,0.3,1.0):
        P=prof(m); g,l,th=Gtheta_min(P); out[m]=(g,l,th); print("m=%5.2f theta/d*=%.4f  min G_theta=%.4f at lam_d*=%.3f (lam_theta=%.4f)"%(m,th,g,l,l*th),flush=True)
    P=prof(0.0); print("Blasius with rotation (Rh = Re^2*Omega*delta*/U, >0 same sense as concave-wall centrifugal):")
    for Rh in (-4,-2,-1,0,1,2,4):
        try: g,l,th=Gtheta_min(P,Rh); print("Rh=%+d  min G_theta=%.4f lam_d*=%.3f"%(Rh,g,l),flush=True); out[('rot',Rh)]=(g,l)
        except Exception as e: print("Rh",Rh,"no marginal root (",e,")"); out[('rot',Rh)]=None
    pickle.dump(out,open('curv/fs_rot.pkl','wb'))
