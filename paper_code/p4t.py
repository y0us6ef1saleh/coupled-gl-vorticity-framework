from phys4run import *
nit=int(sys.argv[3]);k=(float(sys.argv[1]),float(sys.argv[2]));rc=run(*k,nit=nit,T=float(sys.argv[4]));ref=C.RAW[k]
print("nit",nit,k,"t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc,ref),flush=True)
