import os,sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
os.environ['TH_DEG']='60'
Re=13435.0
R=pickle.load(open('tr_R60h28.pkl','rb'));allm=list(R[0][2].keys())
os.environ['NZ']='86';from e1diag import Diag
Dfull=Diag(Re,allm,8)
m8=[m for m in allm if m[1]<=8]
os.environ['NZ']='26'
D8=Diag(Re,m8,8)
from red3k import RedK,VAR
from cmp3d import y,ys,w
dyn,sl=VAR['M2'];red=RedK(Re,dyn,sl,64,8,0.05,200)
def zero(V,E,pred): return {k:(0*v if pred(k) else v) for k,v in V.items()},{k:(0*v if pred(k) else v) for k,v in E.items()}
rows=[]
print("  t   |A|   dlnA/dt(fd)  g_full  g_m8   g_slaved | m8: -n2  -n2-sidebands | slaved: -n2 -n2-sb")
for i,X in enumerate(R):
    t,U,V0,E0=X
    if t<80 or t>220 or int(t)%20: continue
    fd=None
    if 0<i<len(R)-1: fd=(np.log(abs(R[i+1][2][(1,1)][ys]))-np.log(abs(R[i-1][2][(1,1)][ys])))/(R[i+1][0]-R[i-1][0])
    gf=Dfull.growth(U,V0,E0).real
    V8={k:V0[k].copy() for k in m8};E8={k:E0[k].copy() for k in m8}
    g8=D8.growth(U,V8,E8).real
    Vs={k:V8[k].copy() for k in m8};Es={k:E8[k].copy() for k in m8}
    red.Om=red.omega(U,Vs,Es);red.lu=None;red.J=None;red.solve_slaved(U,Vs,Es,True)
    gs=D8.growth(U,Vs,Es).real
    f=lambda D,V,E:(D.growth(U,*zero(V,E,lambda k:k[0]==2)).real,D.growth(U,*zero(V,E,lambda k:k[0]==2 or (k[0]==1 and k[1]>1))).real)
    a=f(D8,V8,E8);b=f(D8,Vs,Es)
    print("%4d %.2e  %+.3e  %+.3e %+.3e %+.3e | %+.3e %+.3e | %+.3e %+.3e"%(t,abs(V0[(1,1)][ys]),fd,gf,g8,gs,a[0],a[1],b[0],b[1]),flush=True)
