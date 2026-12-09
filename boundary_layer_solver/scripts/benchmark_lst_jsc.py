"""Benchmark: local spatial LST vs Joslin, Streett & Chang (NASA TP-3205, 1992): Jordinson case (Re 998, omega 0.1122, alpha = 0.30859 - 0.0057084i, Table 1) and Re 900, F=86 (omega 0.0774, alpha_i = -0.004509, p.13); and LPSE parallel local mode."""
import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import spatial, profiles as P, Grid
from blsolver.pse import LPSE
for N,ym in ((80,75),(120,75),(120,40)):
    g=Grid(N,0,ym,stretch=10);prof=P.blasius(ymax=ym)
    a=spatial.spatial_mode(g,prof,998.,0.1122,0.0,0.31-0.006j);b=spatial.spatial_mode(g,prof,900.,86e-6*900,0.0,0.27-0.0045j)
    print('N=%d ymax=%d  Re 998 w=0.1122: alpha = %.6f %+.7fj (ref 0.3085912 -0.0057084j) | Re 900 w=%.5f: alpha = %.6f %+.7fj (ref alpha_i -0.004509)'%(N,ym,a.real,a.imag,86e-6*900,b.real,b.imag))
L=LPSE(998.,omega=0.1122,N=100,stretch=10.0,mode='parallel',ymax=40.0);w,v=L.local_modes(L.x0);k=np.argmin(abs(w-(0.3086-0.0057j)));print('LPSE parallel local mode Re 998: alpha = %.6f %+.7fj'%(w[k].real,w[k].imag))
