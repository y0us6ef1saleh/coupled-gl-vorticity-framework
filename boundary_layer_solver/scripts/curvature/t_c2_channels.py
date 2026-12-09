import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
from blsolver.gortler_landau import landau_channels
res={}
for c in [(0.0,0.0,0.5,3.0),(0.3,0.0,0.5,3.0)]:
    r=landau_channels(*c);res[c]=r
    ch=r['channels'];print("m=%.1f lam=%.1f ratio=%.1f  gamma=%.5f  <|w'|^2>(layer 6d*)=%.4g (omega_x part %.3g)"%(c[0],c[2],c[3],r['gamma'],r['W2_mean'],r['W2_wx']))
    for k in ('full','mean','harm'): print("   %-5s beta0=%.4f beta2=%.3f  beta_VS=beta2/<|w'|^2>=%.2f"%(k,ch[k][0],ch[k][1],ch[k][1]/r['W2_mean']),flush=True)
    print("   sum(mean+harm): beta0=%.4f beta2=%.3f"%(ch['mean'][0]+ch['harm'][0],ch['mean'][1]+ch['harm'][1]))
pickle.dump(res,open('curv/c2_channels.pkl','wb'))
