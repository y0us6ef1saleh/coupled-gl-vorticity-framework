import os,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
os.environ['TH_DEG']='60';os.environ['NZ']='26'
from red3k import RedK,VAR
from cmp3d import y,ys,w
R=pickle.load(open('tr_R60h28.pkl','rb'));dyn,sl=VAR['M2'];red=RedK(13435.0,dyn,sl,64,8,0.05,200)
m8=[m for m in R[0][2] if m[1]<=8]
def err(a,b): return np.sqrt(w@abs(a-b)**2)/np.sqrt(w@abs(b)**2)
for X in R:
    t,U,V0,E0=X
    if t<80 or t>200 or int(t)%20: continue
    V={k:V0[k].copy() for k in m8};E={k:E0[k].copy() for k in m8}
    red.Om=red.omega(U,V,E);red.lu=None;red.solve_slaved(U,V,E,True)
    print(int(t),"Om %+.4f"%red.Om," | ".join("%s ratio %.2f shape %.2f"%(k,abs(V[k][ys])/abs(V0[k][ys]),err(V[k],V0[k])) for k in sl))
