"""Blasius oblique-wave transition demo: python demo_blasius.py MMAX A0 T TAG"""
import sys,pickle,numpy as np,time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
mmax=int(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);tag=sys.argv[4]
bl=P.blasius(ymax=30)
sol=Solver.from_squire(bl,1000.,0.2676,45.,default_modes(2,mmax),N=120,dt=0.05)
rec=sol.run(T,a0,ystar=2.0,record_every=20,verbose=True)
pickle.dump({'rec':rec,'par':dict(Re=sol.Re,alpha=sol.alpha,beta=sol.beta,mmax=mmax,a0=a0,N=120,Y=30,ystar=2.0,lam0=sol.lam0)},open('demo_%s.pkl'%tag,'wb'))
print("saved",tag,len(rec))
