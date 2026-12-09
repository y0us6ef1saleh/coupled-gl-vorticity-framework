import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse, spatial, profiles as P, Grid
Re0=729.;F=1e-4
for (N,y1,st) in ((120,40,6),(160,40,6),(160,60,8)):
    prof=P.blasius(ymax=y1);g=Grid(N,0,y1,stretch=st)
    print('ref',N,y1,st,spatial.spatial_mode(g,prof,Re0,F*Re0,0.0))
for (N,y1,st) in ((80,40,6),(80,60,8),(100,60,8)):
    L=pse.LPSE(Re0,F=F,N=N,ymax=y1,stretch=st,mode='parallel');a,q=L.local_mode(L.x0,0.2077-1.8e-5j);print('pse',N,y1,st,a)
