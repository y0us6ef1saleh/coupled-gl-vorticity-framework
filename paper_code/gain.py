from phys3run import *
from sklearn.neural_network import MLPRegressor
import pickle
def labels():
    X=[];G=[]
    for k in C.trn:
        if len(k)==3: continue
        for r in C.RAW[k][::3]:
            Pf=r[5];P=Pf[:4].copy();Re=k[0]
            if abs(P[2]).max()<1e-12: continue
            Om,_=omega(P,Re);p=psi3_phys(P,Re,Om);Pt=Pf[3]
            g=np.real(np.vdot(p,Pt))/np.real(np.vdot(p,p));X.append([np.log(EN(P[1])),(Re-5600)/300]);G.append(g)
    return np.array(X),np.array(G)
if __name__=="__main__":
    X,G=labels();print("gain labels: mean %.3f range %.3f..%.3f"%(G.mean(),G.min(),G.max()))
    pickle.dump((X,G),open('gain.pkl','wb'))
