"""Non-similar linear Goertler march on the actual BL of a prescribed Ue(s), R(s): compare marched amplitude gain with the local frozen-profile N_G of the driver tool.
usage: t_blade_march.py case.json  (concave_wall case)"""
import sys, json, numpy as np, pickle
sys.path.insert(0, '.'); sys.path.insert(0, 'tool')
import wingblade as W
from blsolver.bl import BL
from blsolver.gortler_blade import MarchBL, march_blade, initial_vortex
cfg = json.load(open(sys.argv[1])); w = cfg['concave_wall']; Rec = float(w['Re_c']); sq = np.sqrt(Rec)
Ue = W._fun(w['Ue'], 'Ue'); Rf = W._fun(w['R_over_c'], 'R'); s0, s1 = float(w.get('s_start', 0.004)), float(w.get('s_end', 0.9))
h = 1e-4; Uef = lambda x: float(Ue(x/sq)); dUef = lambda x: float((Ue(x/sq+h)-Ue(x/sq-h))/(2*h))/sq
bl = BL(sq, Uef, dUef, xend=s1*sq, dx=0.5, N=70, x0=s0*sq)
m = MarchBL(bl, N=70); kapf = lambda xi: -1.0/(sq*float(Rf(xi)))
out = {}
for lz in w.get('wavelengths_over_c', [0.004, 0.008, 0.016, 0.032]):
    lam = 2*np.pi/(sq*lz); res = {}
    for tag, (y0, p) in dict(A=(2.5, 2), B=(1.5, 2), C=(4.0, 3)).items():
        q0 = initial_vortex(m, lam, y0, p)
        xs, E, um, q = march_blade(m, sq, lam, kapf, s0, s1, 0.002, q0, every=20)
        res[tag] = (xs, np.sqrt(E))
    out[lz] = res
    xs = res['A'][0]; sel = [np.argmin(abs(xs-t)) for t in (0.1, 0.3, 0.5, 0.7, 0.9) if t <= s1]
    print('lz/c=%.3g lam_L=%.2f' % (lz, lam))
    for tag in 'ABC': a = res[tag][1]; print('  IC %s ln(sqrtE/sqrtE(0.1)): ' % tag + ' '.join('s=%.2f:%+.2f' % (xs[j], np.log(a[j]/a[sel[0]])) for j in sel))
pickle.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'blade_march.pkl', 'wb'))
