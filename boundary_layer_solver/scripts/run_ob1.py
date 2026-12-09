import sys,pickle,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
th=np.deg2rad(45.);R0=1100.;Rend=1700.;F2d=1e-4;Re2d=R0*np.cos(th);omega=F2d*Re2d*np.cos(th)   # 2-D equivalent at Re2d=R0 cos(th), F2d=1e-4
# Squire: omega3 = cos(th) omega2d, omega2d = F2d*Re2d_eq ; here equivalent 2D Reynolds number is Re3*cos(th)
omega=F2d*(R0*np.cos(th))*np.cos(th)
prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10)
k2d=spatial.spatial_mode(g,prof,R0*np.cos(th),F2d*R0*np.cos(th),0.0).real;alpha=k2d*np.cos(th);beta=k2d*np.sin(th)
al=spatial.spatial_mode(g,prof,R0,omega,beta,alpha+0j);print('3D spatial mode at start',al,'omega',omega,'beta',beta,flush=True)
A0=float(sys.argv[1]);tag=sys.argv[2]
N=npse.NPSE(R0,omega=omega,beta=beta,N=80,H=3,K=3,stretch=10.0);print('modes',N.modes)
a,st=N.init_fund(al,A0);t=time.time()
out=N.march(N.x0*(Rend/R0)**2,5.0,st,a,relax=0.4,maxouter=120);amp=N.amplitudes(out);Re=R0*np.sqrt(out['x']/N.x0)
print('A0=%g: not converged %d, outer its max %d, %.0fs'%(A0,(~out['conv']).sum(),out['its'].max(),time.time()-t))
for m in N.modes: print(m,'max u amplitude %.3e at Re=%.0f ; end %.3e'%(np.nanmax(amp[m]),Re[np.nanargmax(amp[m])],amp[m][-1]))
print('alpha_i start %.4e end %.4e'%(out['alpha'][0].imag,out['alpha'][-1].imag))
pickle.dump(dict(Re=Re,alpha=out['alpha'],amp=amp,its=out['its'],conv=out['conv']),open('ob1_%s.pkl'%tag,'wb'))
