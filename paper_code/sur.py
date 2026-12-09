import numpy as np,pickle
from hyb2 import *
lab=pickle.load(open('labels.pkl','rb'))
def XY(keys):
    X=[];Y=[];Rr=[];G=[]
    for key,k,s,R in lab:
        if key not in keys: continue
        dU=TR[key][k][2]-Ub;X.append(np.r_[coef(dU)*50,(key[0]-5600)/300]);Y.append(s);Rr.append(R);G.append(np.real(g_of(key[0])@dU) if False else 0)
    return np.array(X),np.array(Y),np.array(Rr)
Xt,Yt,Rt=XY(set(train));Xh,Yh,Rh=XY(set(test))
sc=StandardScaler().fit(Xt)
for hs in [(32,32),(64,64)]:
    m=MLPRegressor(hidden_layer_sizes=hs,alpha=1e-4,max_iter=3000,random_state=0).fit(sc.transform(Xt),Yt*1e3)
    p=m.predict(sc.transform(Xh))/1e3
    print(hs,"held-out sigma rms err %.2e  (signal rms %.2e, sigma std %.2e)"%(np.sqrt(np.mean((p-Yh)**2)),np.sqrt(np.mean((Yh-Yh.mean())**2)),Yh.std()))
# linear ridge on POD coefs
from sklearn.linear_model import Ridge
r=Ridge(1e-6).fit(sc.transform(Xt),Yt);p=r.predict(sc.transform(Xh));print("linear",np.sqrt(np.mean((p-Yh)**2)))
# R_b (stress shape) via POD-linear/MLP in coefficients: error vs frozen Rb
print("R shape rms",np.sqrt(np.mean(Rh**2)))
