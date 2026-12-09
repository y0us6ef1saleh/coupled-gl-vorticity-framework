import sys,numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, linear as Lin, Grid
bl=P.blasius(ymax=40);g=Grid(120,0,30)
ex=Lin.most_unstable(g,bl,1000,0.2676)[0]
print("exact profile  lambda=",ex)
for n,smooth,noise in ((80,1e-7,0),(150,1e-7,0),(300,1e-7,0),(150,1e-9,0),(150,1e-5,1e-5),(60,1e-7,0),(150,1e-4,1e-4)):
    y=np.linspace(0,14,n);U=bl(y)[0]+noise*np.random.default_rng(1).standard_normal(n)*(y>0)
    tp=P.from_table(y,U,ymax=30,noise=smooth)
    lam=Lin.most_unstable(g,tp,1000,0.2676)[0]
    print("n=%3d noise=%.0e smooth=%s -> lambda_r err %.2e (rel %.1e), c err %.1e, rms_fit %.1e, H=%.4f"%(n,noise,smooth,lam.real-ex.real,(lam.real-ex.real)/ex.real,(lam.imag-ex.imag),tp.info['rms_fit'],tp.info['H']))
