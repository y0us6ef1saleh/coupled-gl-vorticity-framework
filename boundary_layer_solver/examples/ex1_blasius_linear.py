"""Linear stability of Blasius flow: critical Reynolds number, most unstable wave, oblique (Squire) check."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, linear as Lin, Grid
prof = P.blasius(ymax=40); g = Grid(120, 0, 30)
Rc, ac = Lin.critical_reynolds(g, prof, 450, 650); print("critical Re_delta* = %.2f at alpha*delta* = %.4f" % (Rc, ac))
k, gr = Lin.max_growth(g, prof, 1000.0); print("Re_delta*=1000: most unstable alpha = %.4f, temporal growth rate = %.4e" % (k, gr))
th = np.deg2rad(45)
l2 = Lin.eigenvector_v_eta(g, prof, 1000*np.cos(th), k, 0)[0]; l3 = Lin.eigenvector_v_eta(g, prof, 1000., k*np.cos(th), k*np.sin(th))[0]
print("oblique 45 deg at Re=1000/cos: lambda = %.6e (Squire: cos(th)*lambda_2D = %.6e)" % (l3.real, (np.cos(th)*l2).real))
