import sys,os
from td5 import *
dt=float(sys.argv[1]);tag=sys.argv[2]
truth(5650.,0.004,float(os.environ.get("TT","1100")),dt,int(10/dt),tag)
