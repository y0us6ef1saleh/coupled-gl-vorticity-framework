import numpy as np,pickle
from pnl import *
sol=Sol(4,True);z=init(sol,0.0005);out=[]
for a in np.concatenate([np.arange(0.0005,0.004,0.0005),np.arange(0.004,0.07,0.002)]):
    z,nr=newton(sol,z,a,it=60,tol=1e-10)
    Re=sol.unpack(z)[2]
    out.append((a,Re,nr))
    if nr>1e-8: print("fail",a,nr);break
print([(round(a,4),round(Re,1)) for a,Re,nr in out[::4]])
pickle.dump(out,open('harmcurve.pkl','wb'))
