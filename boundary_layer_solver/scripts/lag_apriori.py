import sys,pickle,numpy as np,time,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'.')
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
f,bH,mm,times,nlf,out=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),[int(x) for x in sys.argv[4].split(',')],sys.argv[5],sys.argv[6]
A=pickle.load(open(f,'rb'));pr=A['par'];prof=P.falkner_skan(bH,ymax=30)
sol=Solver(prof,pr['Re'],pr['alpha'],pr['beta'],default_modes(2,mm),N=120);sol.ystar=pr.get('ystar',2.0);sol.lam0=pr['lam0']
rec=A['rec'];T=np.array([r[0] for r in rec]);NL=pickle.load(open(nlf,'rb'));pert=[(1,1),(1,3),(1,5)];h=20
def es(i,ti):
    t,dU,V,E=rec[i];st={m:(V[m],E[m]) for m in V if m[0]==0};return Dg.chain_eigsystem(sol,dU,st,pert,ti)
rows=[]
for tt,b,r,g in NL:
    i=int(np.where(T==tt)[0][0]);lam,x,psi=es(i,r['omega']);lm,xm,_=es(i-1,lam.imag);lp,xp,_=es(i+1,lam.imag)
    gam=-(psi@(xp-xm))/(2*h);lag=g-r['g1']
    print("t=%d lag(measured actual-g1) %+.3e | gamma predicted (first-order) Re %+.3e Im %+.3e | ratio %.2f"%(tt,lag,gam.real,gam.imag,gam.real/lag),flush=True);rows.append((tt,lag,gam))
pickle.dump(rows,open(out,'wb'))
