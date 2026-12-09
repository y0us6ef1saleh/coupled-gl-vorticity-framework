"""Test of blsolver.cf_pse.CFPSE (stationary crossflow LPSE) against local LST on the ASU alpha=-4 liner base flow (Re_n=Re_c cos^2, Re_c=3.81e6).
usage: t_cfpse.py beta xs_over_c xend_over_c"""
import sys,os,time,numpy as np
B=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'));sys.path[:0]=[B,B+'/scripts/airfoil_stage1']
os.environ.setdefault('COORDS',B+'/tool/examples/nlf2_0415_selig.dat')
from build_base_cf import build
from blsolver.cf_pse import CFPSE
from blsolver import lst3d
beta=float(sys.argv[1]);xs0=float(sys.argv[2]);xe=float(sys.argv[3])
t=time.time();bl,Ws,sq=build(B+'/tool/examples/nlf_panel_liner_a-4.csv',1.905e6);print('base built %.0fs  sq=%.1f'%(time.time()-t,sq),flush=True)
g=bl.grid;Wa=np.array(Ws);X=np.array(bl.xs)
def prof_at(x):
    i=np.searchsorted(X,x);i=min(max(i,1),len(X)-1);w=(x-X[i-1])/(X[i]-X[i-1]);U=(1-w)*bl.Us[i-1]+w*bl.Us[i];W=(1-w)*Wa[i-1]+w*Wa[i];return U,W
def lst_alpha(x,guess=None):
    U,W=prof_at(x);U1=g.D@U;U2=g.D@U1;W1=g.D@W;W2=g.D@W1;pr=lambda y:(U,U1,U2,W,W1,W2)
    w=lst3d.spatial_eigs(g,pr,sq,0.0,beta);w=w[(w.real<-0.1)&(w.real>-1.5)&(abs(w.imag)<0.05)]
    return w if guess is None else w[np.argmin(abs(w-guess))]
x0=xs0*sq;print('LST candidates at x/c=%.2f:'%xs0,np.round(lst_alpha(x0),4))
a_l=lst_alpha(x0);a_l=a_l[np.argmin(a_l.imag)];print('LST alpha (most unstable) = %.5f%+.5fi'%(a_l.real,a_l.imag))
# 1) eigenvalue of the PSE operator with FROZEN base at x0
pf=CFPSE(bl,Ws,beta,frozen=x0);w,v=pf.local_modes(x0);k=np.argmin(abs(w-a_l));print('PSE-operator local eigenvalue (frozen base): %.5f%+.5fi   |diff to LST| = %.2e'%(w[k].real,w[k].imag,abs(w[k]-a_l)))
# 2) parallel PSE march (frozen base) from x0 over 40 L: growth rate vs LST
pf.x0=x0;q0=v[:,k]/np.abs(v[:pf.nb,k]).max();a=w[k];dx=2.0;q=q0.copy();x=x0;E0=pf.inner(q,q).real
for i in range(20): q,a,it,h=pf.step(q,a,x,dx);x+=dx
Ef=pf.inner(q,q).real;print('frozen-base PSE march 40 L: alpha_i(PSE)=%.5f vs LST %.5f ; growth from energy: %.5f per L (=-alpha_i if exact)'%(a.imag,a_l.imag,-0.5*np.log(Ef/E0)/(x-x0)*-1*-1))
# 3) non-parallel PSE march vs LST-integrated N, same beta
pn=CFPSE(bl,Ws,beta);pn.x0=x0;wn,vn=pn.local_modes(x0);kn=np.argmin(abs(wn-a_l));q=vn[:,kn]/np.abs(vn[:pn.nb,kn]).max();a=wn[kn];x=x0;dx=float(sys.argv[4]) if len(sys.argv)>4 else 2.0
xe_L=xe*sq;xs=[x];N_pse=[0.0];N_lst=[0.0];Ei=pn.inner(q,q).real;A_l=a_l;nl=0.0;gl_prev=-a_l.imag;t=time.time();phi=0.0;a_prev=a
while x<xe_L-1e-9:
    q,a,it,h=pn.step(q,a,x,dx);x+=dx;phi+=0.5*(-a_prev.imag-a.imag)*dx;a_prev=a
    try: al=lst_alpha(x,A_l);A_l=al
    except Exception: al=A_l
    nl+=0.5*(gl_prev+(-al.imag))*dx;gl_prev=-al.imag
    if len(xs)%20==0 or x>=xe_L-1e-9:
        Ne=phi+0.5*np.log(pn.inner(q,q).real/Ei);xs.append(x);N_pse.append(Ne);N_lst.append(nl);print('x/c=%.3f  N_PSE(phi+shape energy)=%.3f  N_LST(int -alpha_i)=%.3f  alpha_PSE=%.4f%+.4fi alpha_LST=%.4f%+.4fi  it=%d'%(x/sq,Ne,nl,a.real,a.imag,al.real,al.imag,it),flush=True)
    else: xs.append(x);N_pse.append(np.nan);N_lst.append(nl)
print('time %.0fs'%(time.time()-t))
