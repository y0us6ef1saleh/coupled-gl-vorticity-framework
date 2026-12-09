import sys,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import pse, spatial, profiles as P, Grid
Re0=729.;F=1e-4
# local reference (v-eta solver in delta* units)
prof=P.blasius(ymax=40);g=Grid(120,0,40,stretch=6)
al_ref=spatial.spatial_mode(g,prof,Re0,F*Re0,0.0);print('ref v-eta alpha_dstar',al_ref)
for N in (60,80,100):
    L=pse.LPSE(Re0,F=F,N=N,mode='parallel')
    t=time.time();a,q=L.init_local(al_ref+0j);print(N,'alpha PSE-op',a,'diff',abs(a-al_ref),time.time()-t)
