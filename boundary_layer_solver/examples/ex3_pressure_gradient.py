"""Falkner-Skan family (pressure gradient): critical Reynolds numbers, then a short oblique run for an adverse gradient.
Adverse gradient (betaH<0, e.g. upper surface of a wing / suction side of a blade, decelerating) destabilises strongly."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, linear as Lin, Grid, Solver, default_modes
g = Grid(110, 0, 40)
for b in (-0.1, 0.0, 0.3):
    p = P.falkner_skan(b, ymax=40); R, a = Lin.critical_reynolds(g, p, 40, 20000)
    print("betaH=%+.2f  H=%.3f  Re_delta*,crit = %.1f (alpha=%.3f)" % (b, p.info['H'], R, a))
p = P.falkner_skan(-0.1, ymax=30)
sol = Solver.from_squire(p, 400., 0.3824, 45., default_modes(2, 14), N=120)
rec = sol.run(360, 3e-4, ystar=1.5, record_every=20)
