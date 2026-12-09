import sys;sys.path.insert(0,'.');import numpy as np
from blsolver.bl import BL
from blsolver.swept import march_W
from scipy.integrate import solve_ivp
Re0=707.;ok=True
# T1 flat plate: W/We = U/Ue exactly (same equation)
bl=BL(Re0,lambda x:1.0+0*x,lambda x:0*x,xend=Re0/1.72078**2*4,dx=1.0,N=80);Ws=march_W(bl,0.6)
err=max(np.abs(np.array(W)/0.6-U).max() for W,U in zip(Ws[1:],bl.Us[1:]));print('T1 flat plate: max|W/We - U/Ue| = %.2e'%err);ok&=err<2e-3
# T2 swept Falkner-Skan m=0.3 (Ue = (x/x0)^m): W(eta) should be the similarity solution g''+f g'=0 at every x
m=0.3;x0=40.;Ue=lambda x:(x/x0)**m;dUe=lambda x:m/x0*(x/x0)**(m-1)
bl=BL(Re0,Ue,dUe,xend=x0*6,dx=0.5,N=100,x0=x0,m0=m);Ws=march_W(bl,0.8)
from blsolver.swept import start_W
ref0=start_W(bl,0.8)
i=-1;x=bl.xs[i];eta_scale=np.sqrt((m+1)/2*Re0*Ue(x)/x)   # eta = y sqrt((m+1)/2 Ue Re0/x)
# similarity W as function of eta must be x-independent: compare W(y) at x with start W evaluated at same eta
yg=bl.grid.y;eta=eta_scale*yg;eta0=np.sqrt((m+1)/2*Re0*Ue(x0)/x0)*yg
W_sim=np.interp(eta,eta0,ref0);msk=eta<30
e2=np.abs(Ws[i]-W_sim)[msk].max()/0.8;print('T2 swept FS m=0.3: max|W - similarity|/We at x/x0=6: %.2e'%e2);ok&=e2<2e-3
print('ALL PASS' if ok else 'FAILED')
