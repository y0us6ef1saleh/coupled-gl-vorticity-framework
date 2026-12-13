"""S1: a-priori accuracy of the E2 force (wave force on the x-averaged flow) versus the number of n=1 sidebands kept.
usage: TH_DEG=45 python3 s1.py Re file tmax tag
WAVE force (total minus the n=0 self-interaction) error = ||Fw_kept - Fw_full|| / ||Fw_full|| (wall-normal weighted L2), exactly as in e2diag.py."""
import sys,os,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
sys.path.insert(0,os.environ['CODE']);from e1diag import *
Re=float(sys.argv[1]);f=sys.argv[2];tmax=float(sys.argv[3]);tag=sys.argv[4]
R=pickle.load(open(f,'rb'));modes=list(R[0][2].keys());D=Diag(Re,modes,8);ts=D.ts
def nrm(a): return np.sqrt(w@abs(a)**2)
def keep(V,E,pred): return {k:(v if pred(k) else 0*v) for k,v in V.items()},{k:(v if pred(k) else 0*v) for k,v in E.items()}
ms=[1,3,5,7,9]
res=[]
for X in R:
    t=X[0]
    if t>tmax: continue
    _,U,V,E=X
    Vz,Ez=keep(V,E,lambda k:k[0]==0);Fz,h0z=ts.nl(U,Vz,Ez)          # n=0 self-interaction only
    Ft,h0t=ts.nl(U,V,E);row=[t,abs(V[(1,1)][ys])]
    Wt={m:Ft[(0,m)][0]-Fz[(0,m)][0] for m in (2,4)};Wh=h0t-h0z          # WAVE force = total - n=0 self part
    for mk in ms:
        V1,E1=keep(V,E,lambda k:k[0]==0 or (k[0]==1 and k[1]<=mk))
        F1,h01=ts.nl(U,V1,E1)
        row+= [nrm((h01-h0z)-Wh)/nrm(Wh)]+[nrm((F1[(0,m)][0]-Fz[(0,m)][0])-Wt[m])/nrm(Wt[m]) for m in (2,4)]
    res.append(row)
a=np.array(res);np.save('s1w_%s.npy'%tag,a)
print(tag,"cols: t |v11| then for kept (1,m<=1,3,5,7,9): [h0 err,(0,2) err,(0,4) err]")
for mi,mk in enumerate(ms):
    c=2+3*mi
    print("  kept (1,m<=%d): max err  mean-flow %.4f  (0,2) %.4f  (0,4) %.4f   [t of max (0,2)=%d]"%(mk,a[:,c].max(),a[:,c+1].max(),a[:,c+2].max(),a[a[:,c+1].argmax(),0]))
