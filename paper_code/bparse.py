import re,numpy as np,sys
def load(f):
    rows=[]
    for l in open(f):
        m=re.match(r"\s*(\d+) A=([\d.e+-]+) \| dlam: full ([+-][\d.e+-]+) U ([+-][\d.e+-]+) S ([+-][\d.e+-]+) \| nl ([+-][\d.e+-]+) \(beta=([\d.+-]+)\) \| ens ([\d.e+-]+) Estr ([\d.e+-]+)",l)
        if m: rows.append([float(x) for x in m.groups()])
        elif l.startswith('lam0'): lam0=l.strip()
    return np.array(rows)
for f,name,tw in (('b30a.log','30° 2e-4',1000),('b30b.log','30° 4e-4',1200),('b45b.log','45° 4e-4',600),('b60a.log','60° 2e-4',1000),('b60b.log','60° 4e-4',230)):
    r=load(f)
    if len(r)==0: print(name,"no data");continue
    t,A,df,dU,dS,nl,beta,ens,Es=r.T
    print("== %s (n=%d, t<=%d): max|nl| %.1e | max|dlam_full| %.1e | max|dU| %.1e max|dS| %.1e | max|nl|/max|dlam_full| %.3f | beta range %.1f..%.1f"%(name,len(t),t.max(),abs(nl).max(),abs(df).max(),abs(dU).max(),abs(dS).max(),abs(nl).max()/abs(df).max(),beta.min(),beta.max()))
    # sign pattern / cancellation
    i=np.argmax(abs(dU));print("   at t=%d: dU %+.2e dS %+.2e full %+.2e (cancellation ratio |full|/|dU|=%.2f)"%(t[i],dU[i],dS[i],df[i],abs(df[i])/abs(dU[i])))
    # linear fits of the two single effects
    for nm,y,x in (("dU~sqrt(ens)",dU,np.sqrt(ens)),("dS~sqrt(Estr)",dS,np.sqrt(Es))):
        c=(x@y)/(x@x);p=c*x;print("   %s coef %.3f R2(through origin) %.3f"%(nm,c,1-((y-p)**2).sum()/((y-y.mean())**2).sum()))
