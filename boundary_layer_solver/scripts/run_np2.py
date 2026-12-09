import sys,time;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import npse, spatial, profiles as P, Grid
F=1e-4;R0=758.;Rend=1300.;prof=P.blasius(ymax=40);g=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(g,prof,R0,F*R0,0.0)
tag=sys.argv[1];modes={'noMean':[(1,0),(2,0),(3,0)],'meanOnly':[(0,0),(1,0)],'harm2only':[(1,0),(2,0)]}[tag];A0=float(sys.argv[2])
N=npse.NPSE(R0,F=F,N=100,H=3,stretch=10.0,modes=modes);a,st=N.init_fund(al,A0)
out=N.march(N.x0*(Rend/R0)**2,4.0,st,a);amp=N.amplitudes(out)
print(tag,'A0=%g A1(end)=%.4e  ratio A1/A0=%.3f (linear 5.2)  outer its max %d'%(A0,amp[(1,0)][-1],amp[(1,0)][-1]/A0,out['its'].max()))
