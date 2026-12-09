import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from e1diag import *
Re=float(sys.argv[1]);f=sys.argv[2];tag=sys.argv[3]
R=pickle.load(open(f,'rb'));modes=list(R[0][2].keys());D=Diag(Re,modes,8);ts=D.ts;Dm=ts.D;W=ts.w
def scaled(V,E,s):
    ff=lambda k: s if k[0]==1 else (s*s if k[0]==2 else 1.0)
    return {k:v*ff(k) for k,v in V.items()},{k:v*ff(k) for k,v in E.items()}
def energy(V,E,m):
    n,mm=m;k2=(n*AL3)**2+(mm*BE3)**2;v=V[m];e=E[m]
    return 0.5/k2*(W@(abs(Dm@v)**2+k2*abs(v)**2)+W@abs(e)**2)
def enstr(V,E,m):
    n,mm=m;kx=n*AL3;kz=mm*BE3;k2=kx*kx+kz*kz;v=V[m];e=E[m]
    Dv=Dm@v;u=1j/k2*(kx*Dv-kz*e);wv=1j/k2*(kz*Dv+kx*e)
    ox=Dm@wv-1j*kz*v;oz=1j*kx*v-Dm@u;oy=e
    return W@(abs(ox)**2+abs(oy)**2+abs(oz)**2)
rows=[]
for X in R:
    t,U,V,E=X
    g1=D.growth(U,V,E).real;g0=D.growth(U,*scaled(V,E,1e-3)).real
    E11=energy(V,E,(1,1));O11=enstr(V,E,(1,1))
    dU=U-(1-y**2);ens_mean=W@(Dm@dU)**2;vel_mean=W@dU**2
    Estr=sum(energy(V,E,(0,m)) for m in (2,4,6,8) if (0,m) in V);Ostr=sum(enstr(V,E,(0,m)) for m in (2,4,6,8) if (0,m) in V)
    E13=sum(energy(V,E,(1,m)) for m in (3,5,7) if (1,m) in V)
    rows.append((t,E11,g1-g0,O11,ens_mean,vel_mean,Estr,Ostr,E13))
rows=np.array(rows);pickle.dump(rows,open('e1reg2_%s.pkl'%tag,'wb'));print(tag,rows.shape)
