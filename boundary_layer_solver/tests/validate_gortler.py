"""Validation of the parallel Goertler / Coriolis eigenproblem (blsolver/gortler.py). ALL independent published/analytic references."""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..'))
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from blsolver.gortler import cheb, sigma_max
N=48; D1,x=cheb(N); y=(1-x)/2; D=2*D1; ok=True
def chk(name,val,ref,tol):
    global ok; good=abs(val-ref)<=tol*abs(ref); ok&=good; print('%-58s %12.6f  ref %12.6f  %s'%(name,val,ref,'PASS' if good else 'FAIL'))
# 1) narrow-gap Taylor-Couette, inner cylinder rotating (U=1-y, U'=-1): Ta_c=3390 (2*G2_c), lambda_c=3.12 (Taylor 1923 / Chandrasekhar)
U=1-y; U1=-np.ones_like(y)
crit=lambda lam: brentq(lambda g: sigma_max(y,D,U,U1,lam,1.0,g)[0].real,200,1e5,xtol=1e-6)
r=minimize_scalar(crit,bracket=(2.5,3.1,3.7),tol=1e-8); chk('Taylor-Couette narrow gap  Ta_c=2G^2',2*r.fun,3390,2e-3); chk('Taylor-Couette lambda_c',r.x,3.12,5e-3)
# 2) constant-shear flow with Coriolis only: marginal 2*rot*(S-2rot)*Re^2 = Ra_c of rigid-rigid Rayleigh-Benard (1707.762, k=3.1163)
S=1.0; U=S*y; Re=1000.0
def sm(c,lam):
    rot=(S-np.sqrt(S*S-4*c/Re**2))/4; return sigma_max(y,D,U,S*np.ones_like(y),lam,Re,0.0,rot=rot)[0].real
r=minimize_scalar(lambda l: brentq(lambda c: sm(c,l),100,5e4,xtol=1e-8),bracket=(2.8,3.1,3.5),tol=1e-9)
chk('Coriolis plane Couette -> Rayleigh-Benard Ra_c',r.fun,1707.762,1e-5); chk('  critical wavenumber',r.x,3.1163,1e-3)
# 3) inviscid epicyclic limit: sigma^2 = 2*rot*(S-2*rot) for kap=0; rot=S/4 -> sigma=0.5; stable for rot<0 and rot>S/2
Re=1e5; lam=20.0
s=lambda rot: sigma_max(y,D,U,S*np.ones_like(y),lam,Re,0.0,rot=rot)[0].real
chk('inviscid growth rate, rot=S/4 (lam=20, Re=1e5)',s(0.25),0.5,3e-2)
st=(s(-0.1)<=1e-6) and (s(0.6)<=1e-6) and (s(0.25)>0.1); ok&=st; print('stability sign outside (0,S/2): %s'%('PASS' if st else 'FAIL'))
print('ALL PASS' if ok else 'SOME FAIL')
