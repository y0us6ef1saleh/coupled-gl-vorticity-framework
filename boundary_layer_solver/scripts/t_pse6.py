import sys,pickle;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse, spatial, profiles as P, Grid
class T(pse.LPSE):
    def __init__(s,*a,off=(),**k): super().__init__(*a,**k);s.off=off
    def base(s,x):
        b=super().base(x)
        for k in s.off: b[k]=b[k]*0
        return b
g=Grid(80,0,40,stretch=6);prof=P.blasius(ymax=40)
res={}
for F,R0,Rend in((1e-4,758.,1300.),(0.5e-4,1108.,2200.)):
    a0=spatial.spatial_mode(g,prof,R0,F*R0,0.0)
    for tag,off in(('full',()),('quasi',('V','Ux','Vx'))):
        L=T(R0,F=F,N=80,off=off);a,q=L.init_local(a0);xe=L.x0*(Rend/R0)**2
        X,AL,Q,IT=L.march(xe,4.0,q,a);Re=R0*np.sqrt(X/L.x0);ai=-AL.imag
        Np=np.concatenate([[0],np.cumsum(0.5*(ai[1:]+ai[:-1])*np.diff(X))])
        um=np.array([L.umax(qq) for qq in Q]);Gp=np.log(um/um[0])+Np
        st=np.arange(0,len(X),12);gl=a;ail=[];shape=[]
        for i in st:
            al,v=L.local_mode(X[i],gl);gl=al;ail.append(al.imag)
            n=L.nb;nm=np.sqrt(L.inner(v,v).real);shape.append(np.abs(v[:n]).max()/nm)
        ail=np.array(ail);shape=np.array(shape);Nl=np.concatenate([[0],np.cumsum(0.5*(-ail[1:]-ail[:-1])*np.diff(X[st]))])
        Gl=Nl+np.log(shape/shape[0])
        res[(F,tag)]=dict(Re=Re[st],Gp=Gp[st],Gl=Gl,Np=Np[st],Nl=Nl,alpha_i_p=AL.imag[st],alpha_i_l=ail)
        k=Gp[st].argmax();j=Gl.argmax()
        print('F=%g %s: PSE max|u| growth max %.4f at Re=%.0f | local-adiabatic max|u| growth max %.4f at Re=%.0f | diff at peak-of-PSE %.4f | final diff %.4f'%(F,tag,Gp[st][k],Re[st][k],Gl[j],Re[st][j],Gp[st][k]-Gl[k],Gp[st][-1]-Gl[-1]),flush=True)
pickle.dump(res,open('lpse_vs_local2.pkl','wb'))
