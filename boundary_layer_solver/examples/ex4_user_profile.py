"""Use your own boundary-layer profile (wing section, turbine blade, measurement or another code).
File: two columns  y/delta*  and  U/Ue   (y from the wall, y[0]=0, U -> 1 at the top).  Re = Ue*delta*/nu.
Here the file is generated from a Falkner-Skan profile only to show the call sequence."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, linear as Lin, Grid, Solver, default_modes
src = P.falkner_skan(0.1, ymax=40); y = np.concatenate([np.linspace(0, 6, 200), np.linspace(6.05, 16, 100)])
np.savetxt('my_profile.csv', np.c_[y, src(y)[0]], delimiter=',')
d = np.loadtxt('my_profile.csv', delimiter=',')
prof = P.from_table(d[:, 0], d[:, 1], ymax=30, noise=1e-7)       # noise = rms error of U in the file (1e-7 clean, ~1e-4 measured)
print(prof.info)                                                  # check rms_fit ~ noise and H plausible
g = Grid(120, 0, 30)
k, gr = Lin.max_growth(g, prof, 2000.0, alo=0.05, ahi=0.5); print("Re=2000: most unstable alpha %.4f growth %.3e" % (k, gr))
sol = Solver.from_squire(prof, 2000., k, 45., default_modes(2, 14), N=120)   # then sol.run(...) as in ex2
