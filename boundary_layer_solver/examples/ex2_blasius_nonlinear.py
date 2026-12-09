"""Nonlinear oblique-wave run in Blasius flow with the growth-rate budget.
Re2d = Re*cos(theta) = 1000, k = 0.2676, theta = 45 deg, a0 = 3e-4 (v11 at y*=2).   ~4 min for mmax=14, T=600."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
sol = Solver.from_squire(P.blasius(ymax=30), 1000., 0.2676, 45., default_modes(2, 14), N=120, dt=0.05)
rec = sol.run(600, 3e-4, ystar=2.0, record_every=20)
S = Dg.summary(sol, rec)
print("t, |v11(y*)|, |v02(y*)|, max|dU|, E11, E_streaks"); print(S[::3])
t, dU, V, E = rec[len(rec)//2]
print("budget at t=%g:" % t, Dg.growth_budget(sol, dU, V, E))
print("REMEMBER: repeat with mmax=20 and accept only the time window where the two runs agree (see README).")
