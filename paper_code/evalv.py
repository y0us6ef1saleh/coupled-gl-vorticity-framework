import warnings;warnings.filterwarnings("ignore")
import os,sys,pickle,numpy as np
v=sys.argv[1];Re=float(sys.argv[2]);a0=float(sys.argv[3])
if v in('V2','V3'):
    os.environ['MS']='4' if v=='V2' else '5';os.environ['NXS']='15' if v=='V2' else '18'
    import phys6run as R
    rec=R.run(Re,a0,T=3500)
else:
    import phys3run as R
    rec=R.run(Re,a0,phys=(v=='V1'))
ref=pickle.load(open('truth5_U8_%d_%g.pkl'%(Re,a0),'rb'));ts=np.array([r[0] for r in ref])
from frozen import Ub,WCC
e=[];m=[]
for t,A,U in rec:
    j=np.argmin(abs(ts-t));e.append(abs(np.log(A/ref[j][4])) if np.isfinite(A) else np.inf)
    d=np.real(ref[j][2])-Ub;m.append(np.sqrt(WCC@(U-Ub-d)**2)/np.sqrt(WCC@d**2+1e-30))
print("EV",v,(Re,a0),"t_end %d max|dlogA| %.3f final %.3f meanflow %.3f A_end %.4f ref_end %.4f"%(len(rec)*10,max(e),np.mean(e[-20:]),np.mean(m[-20:]),rec[-1][1],ref[-1][4]),flush=True)
