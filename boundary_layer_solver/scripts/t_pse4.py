import sys,pickle;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse, spatial, profiles as P, Grid
prof=P.blasius(ymax=40);g=Grid(80,0,40,stretch=6);DS=pse.DSTAR
out={}
for F in(1e-4,0.5e-4):
    Rs=np.linspace(350,2200,38);ai=[];guess=None
    for R in Rs:
        al=spatial.spatial_mode(g,prof,R,F*R,0.0,guess);guess=al;ai.append(al.imag)
    ai=np.array(ai);neg=np.where(ai<0)[0];print('F',F,'unstable Re range ~',Rs[neg[0]],Rs[neg[-1]],'min alpha_i',ai.min())
    R0=Rs[neg[0]]+8.0   # just inside branch I
    # refine: start where alpha_i is small negative
    guess=None
    a0=spatial.spatial_mode(g,prof,R0,F*R0,0.0)
    Rend=Rs[neg[-1]]+60
    L=pse.LPSE(R0,F=F,N=80);a,q=L.init_local(a0);xe=L.x0*(Rend/R0)**2
    X,AL,Q,IT=L.march(xe,4.0,q,a);Re=R0*np.sqrt(X/L.x0)
    ai_p=-AL.imag;N_p=np.concatenate([[0],np.cumsum(0.5*(ai_p[1:]+ai_p[:-1])*np.diff(X))])
    um=np.array([L.umax(qq) for qq in Q]);G_u=np.log(um/um[0])+N_p
    # local e^N on the same Re grid
    st=np.arange(0,len(Re),12);Rl=Re[st];ail=[];guess=None
    for R in Rl:
        al=spatial.spatial_mode(g,prof,R,F*R,0.0,guess);guess=al;ail.append(al.imag)
    ail=np.array(ail)/ (Rl/R0)   # alpha in L0 units: alpha_dstar / s
    N_l=np.concatenate([[0],np.cumsum(0.5*(-ail[1:]-ail[:-1])*np.diff(X[st]))])
    Re,AL,N_p,G_u=Re[st],AL[st],N_p[st],G_u[st]
    out[F]=dict(Re=Re,alpha_p=AL,alpha_l=ail,N_p=N_p,N_l=N_l,G_u=G_u,R0=R0)
    ip=N_p.argmax();il=N_l.argmax()
    print(' start Re0=%.1f  local: Nmax=%.4f at Re=%.0f | LPSE int(-ai): Nmax=%.4f at Re=%.0f | LPSE growth max|u|: max=%.4f at Re=%.0f'%(R0,N_l[il],Re[il],N_p[ip],Re[ip],G_u.max(),Re[G_u.argmax()]))
    # neutral point: first Re where alpha_i crosses zero upward after max
    def zero(Re,a):
        k=np.where((a[:-1]<0)&(a[1:]>=0))[0]; return Re[k[-1]] if len(k) else np.nan
    print(' branch-II (alpha_i crossing 0): local %.1f  LPSE %.1f'%(zero(Re,ail.imag if np.iscomplexobj(ail) else ail),zero(Re,AL.imag)))
pickle.dump(out,open('lpse_vs_local.pkl','wb'))
