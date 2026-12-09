import sys
from td2 import *
Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3])
rec=truth(Re,a0,T,0.05,100,"h_%d_%g"%(Re,a0))
print(Re,a0,len(rec),rec[-1][0],rec[-1][4])
