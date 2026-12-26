"""lnJ moyen (x1e4) des codecs de reference sur les 8 recadrages de reglage."""
import csv,sys,numpy as np
from scipy.interpolate import PchipInterpolator as PI
R={}
for f in ('ref_clicdev','v1_clicdev'):
    for r in csv.DictReader(open(f'bench/results/{f}.csv')): R.setdefault((r['codec'],r['image']),[]).append((float(r['psnr']),np.log(float(r['bpp']))))
for c in sorted({k[0] for k in R}):
    M=[]
    for i in range(8):
        q=np.array(sorted(R.get((c,f't{i:02d}'),[])))
        if len(q)<4: continue
        p=np.linspace(q[0,0],q[-1,0],2000);b=np.exp(PI(q[:,0],q[:,1])(p))
        M.append([np.log(1e4*(10**(-p/10)+1e-3*2**(l/4)*b)).min() for l in (-7,0,6,13)])
    print(c,len(M),'%.4f'%np.mean(M),np.round(np.mean(M,0),3))
