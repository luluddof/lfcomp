"""BD-rate v2 (et v1) contre AVIF 10 bits sur les recadrages CLIC de validation."""
import csv,sys,numpy as np
sys.path.insert(0,'bench');from metrics import bd_rate
R={}
for f in('ref_clicdev','v1_clicdev','v2_clicdev'):
    for r in csv.DictReader(open(f'bench/results/{f}.csv')): R.setdefault((r['codec'],r['image']),[]).append((float(r['bpp']),float(r['psnr']),-10*np.log10(1-float(r['msssim']))))
for c in sorted({k[0] for k in R}-{'avif444_10b'}):
    for m,nm in((1,'PSNR'),(2,'MS-SSIM')):
        v={}
        for (cc,i),p in sorted(R.items()):
            if cc!=c or len(p)<4: continue
            a,b=np.array(sorted(R['avif444_10b',i])),np.array(sorted(p));v[i]=round(float(bd_rate(a[:,0],a[:,m],b[:,0],b[:,m])[0]),1)
        if v: print(c,nm,'moyenne %+.1f %%'%np.mean(list(v.values())),v)
