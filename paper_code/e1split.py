import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from e1diag import *
Re=float(sys.argv[1]);f=sys.argv[2];step=int(sys.argv[3]);tag=sys.argv[4]
R=pickle.load(open(f,'rb'));modes=list(R[0][2].keys());D=Diag(Re,modes,8)
def zero(V,E,pred):
    return {k:(0*v if pred(k) else v) for k,v in V.items()},{k:(0*v if pred(k) else v) for k,v in E.items()}
def scaled(V,E,s):
    ff=lambda k: s if k[0]==1 else (s*s if k[0]==2 else 1.0)
    return {k:v*ff(k) for k,v in V.items()},{k:v*ff(k) for k,v in E.items()}
rows=[]
for X in R[step-1::step]:
    t,U,V,E=X
    A=abs(V[(1,1)][ys]);g1=D.growth(U,V,E).real
    g0=D.growth(U,*scaled(V,E,1e-3)).real
    g_no2=D.growth(U,*zero(V,E,lambda k:k[0]==2)).real            # remove n=2 modes
    g_no2_nosb=D.growth(U,*zero(V,E,lambda k:k[0]==2 or (k[0]==1 and k[1]>1))).real   # also remove sidebands (1,3..)
    B20=abs(V[(2,0)][ys]);B22=abs(V[(2,2)][ys])
    rows.append((t,A,g1,g0,g1-g_no2,g_no2-g0,B20,B22))
rows=np.array(rows);pickle.dump(rows,open('e1split_%s.pkl'%tag,'wb'))
print(tag);print("  t     |A|     nl_total   nl_from_n2   nl_rest(sidebands etc)   |B20|/A^2   |B22|/A^2")
for r in rows: print("%5d %.2e  %+.2e  %+.2e  %+.2e   %.3e  %.3e"%(r[0],r[1],r[2]-r[3],r[4],r[5],r[6]/r[1]**2,r[7]/r[1]**2))
