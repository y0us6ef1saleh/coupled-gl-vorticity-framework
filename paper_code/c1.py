import os,sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from red3k import RedK
from e1diag import Diag
from ts3d import AL3
from cmp3d import y,ys,w
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);DT=float(sys.argv[4]);KE=int(sys.argv[5]);tag=sys.argv[6]
REB=int(os.environ.get('REB','8'));GEO=int(os.environ.get('GEO','0'));geo=0.0+0j
streaks=[(0,2),(0,4),(0,6),(0,8)];pert=[(1,1),(1,3),(1,5),(1,7)];harm=[(2,0),(2,2),(2,4)];allm=streaks+pert+harm
red=RedK(Re,streaks+pert,harm,64,8,DT,REB);ts=red.ts;D=Diag(Re,allm,8);W=D.ts.w;nb=65;N=64
def eigvec(U,V,E,tgt):
    Vb={m:(V[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm};Eb={m:(E[m].copy() if m[0]==0 else np.zeros(nb,complex)) for m in allm}
    n=len(pert);dim=2*nb*n
    def f_(x):
        Vv={k:v.copy() for k,v in Vb.items()};Ee={k:v.copy() for k,v in Eb.items()}
        for i,m in enumerate(pert): Vv[m]=x[2*i*nb:(2*i+1)*nb].copy();Ee[m]=x[(2*i+1)*nb:(2*i+2)*nb].copy()
        r=D.rhs(U,Vv,Ee,pert);return np.concatenate([np.concatenate([r[m][0],r[m][1]]) for m in pert])
    J=np.zeros((dim,dim),complex);d=1e-8
    for j in range(dim):
        x=np.zeros(dim,complex);x[j]=d;J[:,j]=(f_(x)-f_(-x))/(2*d)
    lam,Vec=np.linalg.eig(J)
    ok=np.where((abs(lam.imag-tgt)<0.02)&(abs(lam.real)<0.05))[0]
    if len(ok)==0: ok=np.array([np.argmin(abs(lam.imag-tgt)+10*(abs(lam.real)>0.05))])
    best=max(ok,key=lambda k:np.sqrt(W@abs(Vec[0:nb,k])**2)/np.linalg.norm(Vec[:,k]))
    x=Vec[:,best];x=x/x[ys]
    Vs={m:x[2*i*nb:(2*i+1)*nb].copy() for i,m in enumerate(pert)};Es={m:x[(2*i+1)*nb:(2*i+2)*nb].copy() for i,m in enumerate(pert)}
    Vi=np.linalg.inv(Vec);psi=Vi[best]*Vec[ys,best]
    return lam[best],Vs,Es,psi,x
U,V,E,c=ts.init(a0);tgt=-AL3*c.real;amp=a0;prev=None;rec=[];t0=time.time();nst=int(round(T/DT));outn=int(round(10/DT));red.Om=tgt;stats=[]
for k in range(nst):
    if k%KE==0:
        lam,Vs,Es,psi,xn=eigvec(U,V,E,tgt);tgt=lam.imag
        if GEO and k>0: geo=-(0.5*(psi+psi_o))@((xn-x_o)/(k*DT-t_o)); 
        psi_o=psi;x_o=xn;t_o=k*DT
        if k==0: red.Om=tgt
    for m in pert: V[m]=amp*Vs[m];E[m]=amp*Es[m]
    red.solve_slaved(U,V,E,rebuild=(k%REB==0))
    g=D.growth(U,V,E);red.Om=g.imag
    nlv,h0=ts.nl(U,V,E)
    if prev is None: prev=(nlv,h0)
    for (n,m) in streaks:
        Ai,B,Aei,Be,k2,L=ts.M[(n,m)];a,b=nlv[(n,m)];pa,pb=prev[0][(n,m)]
        r=B@V[(n,m)]+DT*(1.5*a-0.5*pa);r[[0,1,N-1,N]]=0;V[(n,m)]=(Ai@r).real+0j
        r=Be@E[(n,m)]+DT*(1.5*b-0.5*pb);r[[0,N]]=0;E[(n,m)]=1j*(Aei@r).imag
    r=ts.Bu@U+DT*(1.5*h0-0.5*prev[1]);r[0]=0;r[N]=0;Ua=ts.Mui@r;G=(4/3-ts.w@Ua)/(ts.w@ts.Ubv);U=Ua+G*ts.Ubv
    prev=(nlv,h0);amp*=np.exp((g.real+(geo.real if GEO else 0.0))*DT)
    if (k+1)%outn==0:
        for m in pert: V[m]=amp*Vs[m];E[m]=amp*Es[m]
        rec.append(((k+1)*DT,U.copy(),{kk:v.copy() for kk,v in V.items()},{kk:v.copy() for kk,v in E.items()}))
        stats.append(((k+1)*DT,amp,g.real,lam.real))
        if os.environ.get('PART') and len(rec)%10==0: pickle.dump(rec,open(os.environ['PART'],'wb'))
        if not np.isfinite(U).all() or np.abs(U-(1-ts.sol.y**2)).max()>0.6: break
pickle.dump((rec,stats),open('c1_%s.pkl'%tag,'wb'));print("saved",tag,len(rec),"%.0fs"%(time.time()-t0))
