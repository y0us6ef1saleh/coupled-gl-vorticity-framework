from wnl6 import *
print("== A: n=1 Kolmogorov, definitions of |omega|^2 (all normalised by <omega_b^2>)", flush=True)
for k in [0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
    print(line(f"k={k:.1f}", expand_g(k, [(1,1.0)])), flush=True)
