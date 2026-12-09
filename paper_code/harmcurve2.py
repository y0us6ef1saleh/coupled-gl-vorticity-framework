import numpy as np,pickle
from pnl import *
sol=Sol(4,True);z=init(sol,0.0005);out=[];a=0.0005;h=0.0005
while a<0.07:
    z0=z.copy()
    z1,nr=newton(sol,z,a,it=30,tol=1e-10)
    if nr>1e-8:
        z=z0;a-=h;h/=2
        if h<1e-5: print("stop",a);break
        a+=h;continue
    z=z1;Re=sol.unpack(z)[2];out.append((a,Re,nr));h=min(h*1.3,0.002);a+=h
print([(round(x,4),round(r,1)) for x,r,_ in out[::6]])
pickle.dump(out,open('harmcurve.pkl','wb'))
