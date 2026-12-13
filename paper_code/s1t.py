"""S1: a-priori accuracy of the E2 force (wave force on the x-averaged flow) versus the number of n=1 sidebands kept.
usage: TH_DEG=45 python3 s1.py Re file tmax tag
WAVE force (total minus the n=0 self-interaction) error = ||Fw_kept - Fw_full|| / ||Fw_full|| (wall-normal weighted L2), exactly as in e2diag.py."""
import sys,os,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
sys.path.insert(0,os.environ['CODE']);from e1diag import *
Re=float(sys.argv[1]);f=sys.argv[2];tmax=float(sys.argv[3]);tag=sys.argv[4]
R=pickle.load(open(f,'rb'));modes=list(R[0][2].keys());D=Diag(Re,modes,8);ts=D.ts
def tend(m,F):
    r=np.array(F,dtype=complex).copy();r[[0,1,ts.N-1,ts.N]]=0;return D.Mx[(0,m)]@r
def nrm(a): return np.sqrt(w@abs(a)**2)
def keep(V,E,pred): return {k:(v if pred(k) else 0*v) for k,v in V.items()},{k:(v if pred(k) else 0*v) for k,v in E.items()}
ms=sorted({k[1] for k in modes if k[0]==1 and k[1]%2==1})
res=[]
for X in R:
    t=X[0]
    if t>tmax: continue
    _,U,V,E=X
    Vz,Ez=keep(V,E,lambda k:k[0]==0);Fz,h0z=ts.nl(U,Vz,Ez)          # n=0 self-interaction only
    Ft,h0t=ts.nl(U,V,E);row=[t,abs(V[(1,1)][ys]),0.0]
    Wt={m:Ft[(0,m)][0]-Fz[(0,m)][0] for m in (2,4)};Wh=h0t-h0z;row[2]=nrm(Wt[2])          # WAVE force = total - n=0 self part
    for mk in ms:
        V1,E1=keep(V,E,lambda k:k[0]==0 or (k[0]==1 and k[1]<=mk))
        F1,h01=ts.nl(U,V1,E1)
        row+= [nrm((h01-h0z)-Wh)/nrm(Wh)]+[nrm((F1[(0,m)][0]-Fz[(0,m)][0])-Wt[m])/nrm(Wt[m]) for m in (2,4)]+[nrm(tend(m,F1[(0,m)][0]-Fz[(0,m)][0])-tend(m,Wt[m]))/nrm(tend(m,Wt[m])) for m in (2,4)]
    res.append(row)
a=np.array(res);np.save('s1t_%s.npy'%tag,a)
print(tag,"cols: t |v11| then for kept (1,m<=1,3,5,7,9): [h0 err,(0,2) err,(0,4) err]")
for mi,mk in enumerate(ms):
    c=3+5*mi;pk=a[:,2].max()
    print("  kept (1,m<=%2d): force err (0,2) max %.3f | TENDENCY err of v02: max %.3f, n(<=5%%) %d/%d ; (0,4) tendency max %.3f, n(<=5%%) %d/%d"%(mk,a[:,c+1].max(),a[:,c+3].max(),(a[:,c+3]<=0.05).sum(),len(a),a[:,c+4].max(),(a[:,c+4]<=0.05).sum(),len(a)))
