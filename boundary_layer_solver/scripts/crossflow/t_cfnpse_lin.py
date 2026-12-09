"""Linear limit of CFNPSE (amplitude 1e-7, K=2) vs CFPSE and nonlinear sanity.  usage: t_cfnpse_lin.py A0 K x0/c x1/c dx"""
import sys,os,time,numpy as np
B=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'));sys.path[:0]=[B,B+'/scripts/airfoil_stage1']
os.environ.setdefault('COORDS',B+'/tool/examples/nlf2_0415_selig.dat')
from build_base_cf import build
from blsolver.cf_npse import CFNPSE
A0=float(sys.argv[1]);K=int(sys.argv[2]);xs0=float(sys.argv[3]);xe=float(sys.argv[4]);dx=float(sys.argv[5]);beta=0.6
bl,Ws,sq=build(B+'/tool/examples/nlf_panel_liner_a-4.csv',1.905e6);m=CFNPSE(bl,Ws,beta,K=K)
x0=xs0*sq;a_guess=-0.5129-0.0125j
w,v=m.local_modes(x0);a_guess=w[np.argmin(abs(w-a_guess))]
st=m.init_state(x0,a_guess,A0);print('start alpha',st['alpha'],flush=True);t=time.time();n=0
while st['x']<xe*sq-1e-9:
    st,it,h=m.step(st,dx);n+=1
    if n%int(round(0.029*sq/dx)) ==0 or st['x']>=xe*sq-1e-9:
        am=m.amplitudes(st);print('x/c=%.3f N=ln(A1/A0)=%.3f  A1=%.3e urms=%.3e u0max=%.2e w0max=%.2e harm=%s alpha=%.4f%+.4fi it=%d res=%.1e/%.1e/%.1e  [%.0fs]'%(st['x']/sq,np.log(am['A1']/A0),am['A1'],am['urms'],am['u0'],am['w0'],np.array2string(np.array(am['harm']),precision=2),st['alpha'].real,st['alpha'].imag,it,*h[-1],time.time()-t),flush=True)
