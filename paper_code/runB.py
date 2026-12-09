from wnl6 import *
print("== B1: n=2 forcing, even-q family (should equal rescaled n=1: Rec=2*Rec1(k/2))", flush=True)
for k in [1.0, 1.4]:
    print(line(f"n2-even k={k:.1f}", expand_g(k, [(2,1.0)], parity=0)), flush=True)
print("== B2: n=2 forcing, odd-q (sub-harmonic) family", flush=True)
for k in [0.4, 0.8, 1.2, 1.6]:
    print(line(f"n2-odd  k={k:.1f}", expand_g(k, [(2,1.0)], parity=1)), flush=True)
