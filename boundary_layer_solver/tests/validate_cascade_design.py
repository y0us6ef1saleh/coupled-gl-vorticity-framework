"""Regression test for tool/cascade.design_cascade: the camber bracket must not be fooled by the +-90 deg wrap of the computed outlet angle at very large camber.
Found when a nozzle (axial inlet, 70-72 deg exit) and a steam rotor were rejected with 'cannot reach the outlet angle' although 70 deg is reachable (camber ~93 deg)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tool'))
import cascade as CS
ok = True
def chk(name, cond, msg):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + '  ' + msg)
for ai, ao in ((0.0, 70.0), (0.0, 72.0), (0.0, -70.0), (30.53, -70.0), (30.0, -30.0)):
    try:
        d = CS.design_cascade(ai, ao, 0.6, 0.10)
        chk('design %.1f -> %.1f' % (ai, ao), abs(d['achieved_out_deg']-ao) < 0.05, 'camber %.1f deg, achieved %.3f deg' % (d['camber_deg'], d['achieved_out_deg']))
    except ValueError as e:
        chk('design %.1f -> %.1f' % (ai, ao), False, str(e)[:120])
# a genuinely unreachable case must still raise a clear error (not silently return a wrong blade)
try:
    CS.design_cascade(68.97, -68.97, 0.6, 0.10); chk('unreachable symmetric 69 deg at pitch/chord 0.6 raises', False, 'no error raised')
except ValueError as e:
    chk('unreachable symmetric 69 deg at pitch/chord 0.6 raises', 'cannot reach' in str(e), 'error raised with the reachable range in the message')
print('ALL PASS' if ok else 'SOME FAILED'); sys.exit(0 if ok else 1)
