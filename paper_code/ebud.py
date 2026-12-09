import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
from cmp3d import y,w
ref=sys.argv[1];Re=float(sys.argv[2]);times=[int(x) for x in sys.argv[3].split(',')]
R=pickle.load(open(ref,'rb'))
modes=list(R[0][2].keys());Nx=50
ts=TS(Re,modes,64,Nx,0.05)
base=[(1,1),(0,2),(1,3)]
def restr(V,E,keep):
    V2={k:(V[k] if k in keep else 0*V[k]) for k in V};E2={k:(E[k] if k in keep else 0*E[k]) for k in E};return V2,E2
def rate(mode,F,V,E):
    n,m=mode;k2=(n*AL3)**2+(m*BE3)**2;a,b=F[mode]
    ww=ts.w
    Ek=0.5/k2*(ww@(abs(ts.D@V[mode])**2+k2*abs(V[mode])**2)+ww@abs(E[mode])**2)
    d=(1/k2)*(-(ww*V[mode].conj())@a+(ww*E[mode].conj())@b).real if True else 0
    return d/(2*Ek)   # amplitude growth-rate contribution
for t in times:
    X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V,E=X;dU=U-(1-y**2)
    print("== t=%d  |dU|=%.2e  |v11|=%.2e"%(t,np.sqrt(w@dU**2),abs(V[(1,1)][ts.ys])))
    keepA=set(base);VA,EA=restr(V,E,keepA);FA,hA=ts.nl(U,VA,EA)
    VF,EF=V,E;FF,hF=ts.nl(U,VF,EF)
    rows=[]
    print("  full-minus-base forcing: rate11 %+.2e  rate02 %+.2e  |dh0|/|h0base| %.2f"%(rate((1,1),FF,V,E)-rate((1,1),FA,V,E),rate((0,2),FF,V,E)-rate((0,2),FA,V,E),np.sqrt(w@(hF-hA)**2)/np.sqrt(w@hA**2)))
    for k in modes:
        if k in keepA or k==(0,0): continue
        Vk,Ek=restr(V,E,keepA|{k});Fk,hk=ts.nl(U,Vk,Ek)
        rows.append((k,abs(V[k][ts.ys]),rate((1,1),Fk,V,E)-rate((1,1),FA,V,E),rate((0,2),Fk,V,E)-rate((0,2),FA,V,E),np.sqrt(w@(hk-hA)**2)/np.sqrt(w@hA**2)))
    rows.sort(key=lambda r:-max(abs(r[2]),abs(r[3])))
    print("   mode   |v|y*      d_rate11     d_rate02    d|h0|/|h0|")
    for r in rows[:8]: print("   %-7s %.1e   %+.2e   %+.2e   %.3f"%r)
