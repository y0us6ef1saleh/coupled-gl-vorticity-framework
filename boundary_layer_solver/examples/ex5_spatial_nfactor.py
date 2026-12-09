"""Spatial analysis of Blasius flow: exact spatial eigenvalue, Gaster check, branch points and e^N curve at F = 1e-4.
F = omega nu / U^2 (fixed physical frequency).  Local parallel theory: no non-parallel correction."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from scipy.optimize import brentq
from blsolver import profiles as P, spatial as Sp, Grid
prof = P.blasius(ymax=40); g = Grid(100, 0, 30)
w = Sp.temporal_omega(g, prof, 1000., 0.25); gu = Sp.gaster_guess(g, prof, 1000., w.real); ex = Sp.spatial_mode(g, prof, 1000., w.real, 0., gu)
print("Re=1000, omega=%.5f: exact alpha=%.5f%+.3ei ; Gaster alpha_i=%.3e" % (w.real, ex.real, ex.imag, gu.imag))
F = 1e-4; ai = lambda R: Sp.spatial_mode(g, prof, R, F*R, 0.).imag
R1 = brentq(ai, 650, 800, xtol=0.1); R2 = brentq(ai, 1150, 1300, xtol=0.5)
print("F=1e-4: branch I Re=%.1f, branch II Re=%.1f" % (R1, R2))
R, N, a = Sp.n_factor_blasius(g, prof, F, R1+0.5, R2-0.5, nR=60)
print("max N = %.2f at Re_delta*=%.0f" % (N.max(), R[N.argmax()]))
