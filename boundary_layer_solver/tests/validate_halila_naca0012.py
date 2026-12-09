"""Comparison with Halila, Fidkowski, Martins (2019) Table 2 (LST/PSE, NACA 0012, alpha=0, M=0.1, Tu=0.1% -> Ncrit=8.14).
usage: python validate_halila_naca0012.py <dir containing r1e6/airfoil_b1e6.pkl ...>  (pickles from scripts/airfoil_stage1/run_airfoil.py 0012 0 <Re> b<Re> 70 14 60)"""
import pickle,numpy as np,sys,os
from panel import naca4
D=sys.argv[1]
X,Y=naca4('0012',n=400);i=np.argmin(X);Xu,Yu=X[i:],Y[i:]
if Yu.mean()<0: Xu,Yu=X[:i+1][::-1],Y[:i+1][::-1]
S=np.r_[0,np.cumsum(np.hypot(np.diff(Xu),np.diff(Yu)))];x_of_s=lambda s:np.interp(s,S,Xu)
pub={'1e6':(0.493,0.498),'3e6':(0.349,0.333),'5e6':(0.296,0.297),'8e6':(0.246,0.249),'15e6':(0.191,0.192)}
for R,(lst,pse) in pub.items():
    d=pickle.load(open(os.path.join(D,'r%s'%R,'airfoil_b%s.pkl'%R),'rb'));xs=d['xs']/d['sq'];env=d['env'];res=[]
    for Nc in (8.14,9.0):
        j=np.where(env>=Nc)[0]
        if len(j)==0: res.append(None);continue
        k=j[0];s_=xs[k-1]+(Nc-env[k-1])/(env[k]-env[k-1])*(xs[k]-xs[k-1]);res.append(float(x_of_s(s_)))
    print('Re=%s: this code x/c(N=8.14)=%.3f (N=9: %.3f) | published LST %.3f PSE %.3f | diff vs LST %+.1f%% vs PSE %+.1f%%'%(R,res[0],res[1],lst,pse,100*(res[0]-lst)/lst,100*(res[0]-pse)/pse))
