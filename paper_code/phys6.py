import os;os.environ["MM"]=os.environ.get("MS","6");os.environ["NXX"]=os.environ.get("NXS","24")
import numpy as np,pickle,glob,sys,time
import td5;from td5 import *
Lm=lambda n:D2-(n*AL)**2*I
L1=Lm(1);L3=Lm(3)
def bcfix(Mx,rhs=None):
    for r,row in ((0,None),(N,None)): Mx[r]=0;Mx[r,r]=1
    Mx[1]=D[0];Mx[N-1]=D[N]
    if rhs is not None: rhs[[0,1,N-1,N]]=0
def omega(P,Re):
    r=(L1@L1@P[1])/Re-Jterm(P)[1];Mx=L1.astype(complex).copy();bcfix(Mx,r);dp=np.linalg.solve(Mx,r)
    g=np.sum(_w_*np.conj(P[1])*dp)/np.sum(_w_*abs(P[1])**2);return g.imag,g.real
from td5 import _w as _w_
def psi3_phys(P,Re,Om):
    U=np.real(D@P[0]);Upp=D2@U
    P0=P.copy();P0[3]=0;S=Jterm(P0)[3]
    Lam=1j*3*AL*(np.diag(U)@L3-np.diag(Upp))
    Mx=(L3@L3)/Re-Lam-3j*Om*L3;Mx=Mx.astype(complex);rhs=S.copy();bcfix(Mx,rhs);return np.linalg.solve(Mx,rhs)
if __name__=="__main__":
    for f in ['truth5_M8_5650_0.004.pkl','truth5_M8_5500_0.006.pkl']:
        tr=pickle.load(open(f,'rb'));Re=float(f.split('M8_')[1].split('_')[0])
        for k in range(10,350,45):
            P=tr[k][5][:4].copy();Pt=tr[k][5][3].copy();Om,g=omega(tr[k][5][:4],Re)  # omega from truncated (M3) rhs
            p=psi3_phys(P,Re,Om);print(f[11:22],int(tr[k][0]),'A %.3f Om %.4f | psi3 err (phys quasi-steady) %.3f   norm ratio %.3f'%(tr[k][4],Om,np.linalg.norm(p-Pt)/np.linalg.norm(Pt),np.linalg.norm(p)/np.linalg.norm(Pt)))
