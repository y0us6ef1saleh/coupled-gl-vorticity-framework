import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse
Re0=758.;F=1e-4
L=pse.LPSE(Re0,F=F,N=80);D=L.grid.D;D2=L.grid.D2
for x in (L.x0,1.5*L.x0,2.5*L.x0):
    b=L.base(x);U,V=b['U'],b['V']
    res=U*b['Ux']+V*b['Uy']-(D2@U)/Re0
    cont=b['Ux']+D@V
    h=1e-3*x;bp=L.base(x+h);bm=L.base(x-h)
    print('x/x0=%.2f BL-eq residual max %.2e (|UUx| max %.2e) | continuity %.2e | Ux fd err %.2e | Vx fd err %.2e'%(x/L.x0,abs(res[1:-1]).max(),abs(U*b['Ux']).max(),abs(cont[1:-1]).max(),abs((bp['U']-bm['U'])/(2*h)-b['Ux']).max(),abs((bp['V']-bm['V'])/(2*h)-b['Vx']).max()))
# term toggles
class T(pse.LPSE):
    def __init__(s,*a,off=(),**k): super().__init__(*a,**k);s.off=off
    def base(s,x):
        b=super().base(x)
        for k in s.off: b[k]=b[k]*0
        return b
def run(off,start_shift=0.0):
    L=T(Re0,F=F,N=80,off=off);a0,q0=L.init_local(0.2077-1.8e-5j) if False else (None,None)
    return L
import blsolver.spatial as sp
from blsolver import profiles as P, Grid
g=Grid(80,0,40,stretch=6);prof=P.blasius(ymax=40)
a0=sp.spatial_mode(g,prof,Re0,F*Re0,0.0)
for off in ((),('V','Ux','Vx'),('Vx',),('V',),('Ux',)):
    L=T(Re0,F=F,N=80,off=off);a,q=L.init_local(a0);xe=L.x0*(1200/Re0)**2
    X,AL,Q,IT=L.march(xe,4.0,q,a);Re=Re0*np.sqrt(X/L.x0);ai=-AL.imag;Np=np.concatenate([[0],np.cumsum(0.5*(ai[1:]+ai[:-1])*np.diff(X))])
    um=np.array([L.umax(qq) for qq in Q]);G=np.log(um/um[0])+Np
    k=np.where((AL.imag[:-1]<0)&(AL.imag[1:]>=0))[0]
    print('off',off,'int(-ai) at Re=1200: %.4f | max|u| growth: %.4f | alpha_i zero cross Re: %s'%(Np[-1],G[-1],Re[k[-1]] if len(k) else None))
