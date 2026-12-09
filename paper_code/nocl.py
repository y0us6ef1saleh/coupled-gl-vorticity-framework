import warnings;warnings.filterwarnings("ignore")
from phys3run import *
for k in [(5300.,0.012),(5750.,0.003)]:
    rc=run(*k,phys=False);print("NOCL",k,"t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc,C.RAW[k]),"A_final %.4f ref %.4f"%(rc[-1][1],C.RAW[k][-1][4]),flush=True)
