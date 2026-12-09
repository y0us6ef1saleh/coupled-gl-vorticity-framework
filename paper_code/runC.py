from wnl6 import *
print("== C: U = sin y + c sin 2y", flush=True)
for c in [0.25, 0.5]:
    for k in [0.3, 0.5, 0.7]:
        print(line(f"c={c} k={k:.1f}", expand_g(k, [(1,1.0),(2,c)])), flush=True)
