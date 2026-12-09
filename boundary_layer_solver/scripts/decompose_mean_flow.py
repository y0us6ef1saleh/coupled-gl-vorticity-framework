"""Decompose the NPSE growth rate (JSC case, A0 given): mean-flow effect via local LST on U+ubar, compared with the NPSE alpha_i."""
import sys,pickle,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
from blsolver.pse import LPSE
R0=688.315;F=86e-6;A0=float(sys.argv[1]);Rend=float(sys.argv[2])
prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(g,prof,R0,F*R0,0.0,0.2+0j)
N=npse.NPSE(R0,F=F,N=100,H=3,stretch=10.0,modes=[(h,0) for h in range(4)]);a,st=N.init_fund(al,A0)
out=N.march(N.x0*(Rend/R0)**2,4.0,st,a,relax=0.5,maxouter=150)
Re=R0*np.sqrt(out['x']/N.x0)
class Loc(LPSE):
    def __init__(s,ub,x,**k): super().__init__(R0,**k);s.ub=ub;s.xx=x;s.nbase=N
    def base(s,x):
        b=s.nbase.base(s.xx);U=b['U']+s.ub;z=0*U;return dict(U=U,Uy=s.grid.D@U,Ux=z,V=z,Vx=z,Re=R0)
def ai(ub,x,guess):
    L=Loc(ub,x,omega=N.omega,N=100,stretch=10.0,mode='parallel');w,v=L.local_modes(x);return w[np.argmin(abs(w-guess))]
rows=[]
print('Re   alpha_i(NPSE nonlin) alpha_i(NPSE lin, same Re)  | LST alpha_i with U: %s | with U+ubar | dLST(mean) | dNPSE(total)   [x1e3]   ubar_max'%'')
lin=pickle.load(open('jsc_1e-09.pkl','rb')) if False else None
for r in (900,1100,1250,1414,1500):
    j=np.argmin(abs(Re-r));x=out['x'][j];ub=out['st'][j][(0,0)][:N.nb].real;a_n=out['alpha'][j]
    a0=ai(0*ub,x,a_n);a1=ai(ub,x,a_n)
    rows.append((Re[j],a_n,a0,a1))
    print('%5.0f  NPSE alpha %.6f%+.6fj | LST(U) %.6f%+.6fj | LST(U+ub) %.6f%+.6fj | d_alpha_i mean-flow %+.3e | NPSE-LST(U) %+.3e | ubar_max %.2e'%(Re[j],a_n.real,a_n.imag,a0.real,a0.imag,a1.real,a1.imag,(a1-a0).imag,(a_n-a0).imag,abs(ub).max()),flush=True)
pickle.dump(rows,open('decomp_%g.pkl'%A0,'wb'))
