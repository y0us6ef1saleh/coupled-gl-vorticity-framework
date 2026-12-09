import sys
from td3 import *
Re=float(sys.argv[1]);a0=float(sys.argv[2])
truth(Re,a0,3500,0.05,100,"h_%d_%g"%(Re,a0))
