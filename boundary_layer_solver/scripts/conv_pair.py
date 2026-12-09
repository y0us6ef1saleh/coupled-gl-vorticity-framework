import sys,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes
fa,fb,bH,ma,mb,step=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
A=pickle.load(open(fa,'rb'));B=pickle.load(open(fb,'rb'));pr=A['par']
p=P.falkner_skan(bH,ymax=30)
sa=Solver(p,pr['Re'],pr['alpha'],pr['beta'],default_modes(2,ma),N=120);sb=Solver(p,pr['Re'],pr['alpha'],pr['beta'],default_modes(2,mb),N=120)
sa.ystar=sb.ystar=pr['ystar'];print("ystar",pr['ystar'])
for ra,rb in zip(A['rec'],B['rec']):
    t=ra[0]
    if int(t)%step==0:
        a1,b1=abs(sa.amp(ra[2])),abs(sb.amp(rb[2]));a2,b2=abs(sa.amp(ra[2],(0,2))),abs(sb.amp(rb[2],(0,2)))
        print(int(t),"v11 %.3e d %.2f%% | v02 %.3e d %.2f%% | L2dU %.2e"%(b1,100*(a1/b1-1),b2,100*(a2/b2-1),np.sqrt(sb.w@rb[1]**2)))
