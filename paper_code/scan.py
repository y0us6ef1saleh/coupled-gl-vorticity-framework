import numpy as np
from wnl5 import expand
print("k  Rec  R2  R4  sigma'  <W2>  R4/R2  beta_VS_eff=sigma'*R4/<W2>", flush=True)
for k in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    r = expand(k, 4, 24)
    bvs = r['sigma']*r['R4']/r['W2']
    print(f"{k:.2f} {r['Rec']:.4f} {r['R2']:.5f} {r['R4']:.5f} {r['sigma']:.5f} {r['W2']:.5f} {r['R4']/r['R2']:.4f} {bvs:.5f}", flush=True)
