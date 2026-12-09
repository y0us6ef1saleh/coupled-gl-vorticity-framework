import warnings;warnings.filterwarnings("ignore")
import gainrun as G
from phys3run import *
def mk(th,lc=np.log(0.06),w=0.5): return lambda A,Re:1-th*np.exp(-(np.log(A)-lc)**2/(2*w*w))
if __name__=="__main__":
    th=float(sys.argv[1]);G.gfun=mk(th)
    for k in [(5600.,0.005),(5300.,0.012)] if sys.argv[2]=='train' else [(5650.,0.004),(5500.,0.006),(5850.,0.004),(5650.,0.008)]:
        rc=G.rung(*k);ref=C.RAW[k];print("theta=%.2f"%th,k,"t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc,ref),"A_final %.4f ref %.4f"%(rc[-1][1],ref[-1][4]),flush=True)
