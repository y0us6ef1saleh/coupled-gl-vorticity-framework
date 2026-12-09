import os;os.environ['MM']='8';os.environ['NXX']='32'
import numpy as np,pickle,sys
import td5
from td5 import *
from td5 import _w
Lm=lambda n:D2-(n*AL)**2*I
def budget(P,Re):
    A=EN(P[1]);L1=Lm(1)
    Jf=Jterm(P)[1];P0=P.copy();P0[2:]=0;Jn=Jterm(P0)[1]
    ip=lambda a,b:np.real(_w@(np.conj(a)*b))
    visc=-ip(P[1],(L1@L1@P[1])/Re)/A**2
    lin=ip(P[1],Jn)/A**2     # -<psi,(-J)>
    th=ip(P[1],Jf-Jn)/A**2
    return visc,lin,th,visc+lin+th
if __name__=="__main__":
    key=(5650.,0.004);tr=pickle.load(open('truth5_M8_5650_0.004.pkl','rb'))
    L=pickle.load(open('lab8.pkl','rb'))[key]
    for k in range(0,len(tr),35):
        v,l,th,tot=budget(tr[k][5],key[0]);print(round(tr[k][0]),'A %.3f  visc %.2e lin(mean) %.2e T_h %.2e  total %.2e | dlogA/dt(data) %.2e sigma_OS %.2e'%(tr[k][4],v,l,th,tot,L[k][4],L[k][3]))
