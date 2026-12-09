import pickle,numpy as np
r=np.array(pickle.load(open('c1lam.pkl','rb')))
t,A,lf,lU,lS,l0,ens,Es=r.T
dU=lU-l0;dS=lS-l0;df=lf-l0
print("t  dlam_full dlam_U dlam_S  sum(U+S)  ens_mean Estr")
for i in range(0,len(t),5): print(int(t[i]),"%+.2e %+.2e %+.2e %+.2e  %.2e %.2e"%(df[i],dU[i],dS[i],dU[i]+dS[i],ens[i],Es[i]))
def fit(y,cols,names):
    X=np.column_stack(cols);c,res,_,_=np.linalg.lstsq(X,y,rcond=None);p=X@c;r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum();print("  %-22s coef %s R2 %.4f maxerr %.2e (range %.2e)"%(names,np.array2string(c,precision=3),r2,abs(y-p).max(),np.ptp(y)))
for tmax in (700,1000):
    m=t<=tmax;print("=== t<=%d"%tmax)
    print(" U-only effect vs mean-flow enstrophy");fit(dU[m],[ens[m]],"ens");fit(dU[m],[np.sqrt(ens[m])],"sqrt(ens)");fit(dU[m],[ens[m],ens[m]**2],"ens,ens^2")
    print(" S-only effect vs streak energy");fit(dS[m],[Es[m]],"Estr");fit(dS[m],[np.sqrt(Es[m])],"sqrt(Estr)");fit(dS[m],[Es[m],Es[m]**2],"E,E^2")
    print(" full");fit(df[m],[ens[m],Es[m]],"ens,Estr");fit(df[m],[ens[m],np.sqrt(Es[m])],"ens,sqrtEstr");fit(df[m],[ens[m],Es[m],ens[m]*Es[m]],"ens,E,ens*E");fit(df[m],[dU[m]+dS[m]],"additive U+S (scale)")
