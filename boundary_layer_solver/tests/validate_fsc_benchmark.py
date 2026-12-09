"""Published benchmark: stationary crossflow modes of the Falkner-Skan-Cooke layer, m=0.5, sweep 45 deg (W_inf=1),
Re = U delta*/nu: Table 1 of arXiv:1807.05468 (spatial alpha for given beta, omega=0)."""
import sys;sys.path.insert(0,'.');import numpy as np
from scipy.integrate import cumulative_trapezoid
from blsolver import Grid, lst3d as L3
from blsolver.bl import fs_profile
m=0.5;sol=fs_profile(m,emax=60.0);eg=np.linspace(0,60,12001);f,fp,fpp=sol.sol(eg)[:3]
c=np.trapezoid(1-fp,eg);gp=np.exp(-cumulative_trapezoid(f,eg,initial=0));g=cumulative_trapezoid(gp,eg,initial=0);g/=g[-1];gp/=np.trapezoid(gp,eg)
fppp=-f*fpp-(2*m/(m+1))*(1-fp**2);gpp=-f*gp
print('c = int(1-f\')d eta = %.6f'%c)
def prof_fsc(y):
    e=np.minimum(c*y,59.9);I=lambda a:np.interp(e,eg,a)
    return (I(fp),c*I(fpp),c**2*I(fppp),I(g),c*I(gp),c**2*I(gpp))
rows={338:[(-0.0113134,0.3113300,-0.2673790),(-0.0113134,0.2999562,-0.2572778),(-0.0097570,0.4037300,-0.3482950),(-0.0097570,0.2150391,-0.1809680),(-0.0065036,0.4805300,-0.4139413),(-0.0065036,0.1533736,-0.1248766),(-0.0032529,0.5337300,-0.4585129),(-0.0032529,0.1138362,-0.0891467),(0.0,0.5772319,-0.4943765),(0.0,0.0809225,-0.0603090)],
      2000:[(-0.0183378,0.3091000,-0.2676515),(-0.0183378,0.2971172,-0.2571380),(-0.0133520,0.4951000,-0.4260816),(-0.0133520,0.1332301,-0.1099216),(-0.0083213,0.5741000,-0.4905781),(-0.0083213,0.0818596,-0.0633355),(-0.0035869,0.6311000,-0.5359897),(-0.0035869,0.0494499,-0.0351862),(0.0,0.6683642,-0.5651308),(0.0,0.0240432,-0.0153522)]}
for N,ymax,st in ((120,60.0,12.0),(160,60.0,12.0)):
    g_=Grid(N,0,ymax,stretch=st);print('--- grid N=%d ymax=%g'%(N,ymax));worst=0
    for Re,lst in rows.items():
        errs=[]
        for ai,b,ar in lst:
            w=L3.spatial_eigs(g_,prof_fsc,float(Re),0.0,b);ref=ar+1j*ai;k=np.argmin(abs(w-ref));errs.append((abs(w[k]-ref),w[k]))
        print('Re=%d: max |alpha_computed - alpha_published| = %.2e ; example: computed %.7f%+.7fj vs published %.7f%+.7fj'%(Re,max(e[0] for e in errs),errs[0][1].real,errs[0][1].imag,lst[0][2],lst[0][0]));worst=max(worst,max(e[0] for e in errs))
