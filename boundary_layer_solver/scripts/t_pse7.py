import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse
L=pse.LPSE(758.,omega=0.0,beta=0.0,N=80,keep_px=False);n=L.nb
for xf in(1.0,2.0):
    x=xf*L.x0;h=1e-3*x
    b=L.base(x);bp=L.base(x+h);bm=L.base(x-h)
    q=np.concatenate([b['Ux'],b['Vx'],np.zeros(n),np.zeros(n)]).astype(complex)
    qx=np.concatenate([(bp['Ux']-bm['Ux'])/(2*h),(bp['Vx']-bm['Vx'])/(2*h),np.zeros(n),np.zeros(n)]).astype(complex)
    A0,A1,A2,b=L.pieces(x);B=L.Bmat(0.0,b)
    r=A0@q+B@qx
    ru=r[1:n-1];rc=r[3*n+1:4*n-1]
    print('x/x0=%g  u-momentum residual of the x-shift solution: max %.2e (scale |U Uxx|+|Ux^2| ~ %.2e) ; continuity residual %.2e'%(xf,abs(ru).max(),abs(b['Ux']**2).max(),abs(rc).max()))
x=2*L.x0;h=1e-3*x;b=L.base(x);bp=L.base(x+h);bm=L.base(x-h)
q=np.concatenate([b['Ux'],b['Vx'],np.zeros(n),np.zeros(n)]).astype(complex);qx=np.concatenate([(bp['Ux']-bm['Ux'])/(2*h),(bp['Vx']-bm['Vx'])/(2*h),np.zeros(n),np.zeros(n)]).astype(complex)
A0,A1,A2,b=L.pieces(x);B=L.Bmat(0.0,b);r=(A0@q+B@qx)[:n];y=L.grid.y
k=np.argsort(abs(r))[-4:];print('worst nodes y=',y[k],'res',abs(r[k]),'eta',1.72078*y[k]/np.sqrt(2))
print('resid for y<20: %.2e'%abs(r[1:n-1][y[1:n-1]<20]).max())
