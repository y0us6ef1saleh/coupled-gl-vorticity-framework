"""Pre-registered Table 2 test with the crossflow NPSE (RESULTS 44.3).  usage: run_table2_npse.py Re_c A0 [K dx x0 xend] -> prints x_tr for thresholds 0.10/0.15/0.20/0.25, saves urms(x)/Ue(x)"""
import sys,os,time,pickle,numpy as np
B=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'));sys.path[:0]=[B,B+'/scripts/airfoil_stage1']
os.environ.setdefault('COORDS',B+'/tool/examples/nlf2_0415_selig.dat')
from build_base_cf import build
from blsolver.cf_npse import CFNPSE
from blsolver import lst3d
Rec=float(sys.argv[1]);A0=float(sys.argv[2]);K=int(sys.argv[3]) if len(sys.argv)>3 else 4;dx=float(sys.argv[4]) if len(sys.argv)>4 else 2.0;xs0=float(sys.argv[5]) if len(sys.argv)>5 else 0.08;xe=float(sys.argv[6]) if len(sys.argv)>6 else 0.74
Ren=Rec*0.5;sq=np.sqrt(Ren);lcs=float(os.environ.get('LAMCS','0.004'));lam=lcs/np.cos(np.pi/4);beta=2*np.pi/(lam*sq)
cache='/tmp/claude-0/runs/base_%g.pkl'%Rec
bl,Ws,_=build(B+'/tool/examples/nlf_panel_liner_a-4.csv',Ren)
m=CFNPSE(bl,Ws,beta,K=K);x0=xs0*sq
g=bl.grid;X=np.array(bl.xs);Wa=np.array(Ws)
U=np.array(bl.Us)
w,v=m.local_modes(x0);w=w[(w.real<-0.05)&(w.real>-2)&(abs(w.imag)<0.1)];guess=w[np.argmin(w.imag)]
a_,v_=m.local_mode(x0,guess);st=m.init_state(x0,a_,A0);print('Re_c=%g Ren=%g sq=%.1f beta=%.4f start alpha=%s A0=%g K=%d dx=%g'%(Rec,Ren,sq,beta,np.round(a_,4),A0,K,dx),flush=True)
xs=[];ur=[];t=time.time();n=0
Ue=lambda x:float(bl.at(x)['U'][-1])
while st['x']<xe*sq-1e-9:
    st,it,h=m.step(st,dx);n+=1;am=m.amplitudes(st);xs.append(st['x']/sq);ur.append(am['urms']/Ue(st['x']))
xs=np.array(xs);ur=np.array(ur)
res={}
for th in (0.10,0.15,0.20,0.25):
    j=np.where(ur>=th)[0];res[th]=float(np.interp(th,[ur[j[0]-1],ur[j[0]]],[xs[j[0]-1],xs[j[0]]])) if len(j) and j[0]>0 else None
print('x_tr (urms/Ue >= 0.15/0.20/0.25):',res,' urms/Ue at x=%.2f: %.3f   [%.0fs]'%(xs[-1],ur[-1],time.time()-t),flush=True)
pickle.dump(dict(Rec=Rec,A0=A0,K=K,dx=dx,xs=xs,ur=ur,res=res,beta=beta),open('/tmp/claude-0/runs/npse_%g_%g_K%d_dx%g_lam%g.pkl'%(Rec,A0,K,dx,lcs),'wb'))
