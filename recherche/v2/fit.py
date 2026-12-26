"""Essai de reglage par image : fit.py noms lambdas iterations [hp]"""
import sys,time;sys.path[:0]=['.','bench']
import numpy as np,torch,math
from PIL import Image
from lfcomp import codec as C
import metrics
torch.set_num_threads(4)
PID=int(sys.argv[5]) if len(sys.argv)>5 else 1
hp=eval('dict(%s)'%(sys.argv[4] if len(sys.argv)>4 else ''));LJ=[]
for n in sys.argv[1].split(','):
    im=np.array(Image.open(f'data/clic_dev/{n}.png').convert('RGB'))
    for lam in map(float,sys.argv[2].split(',')):
        it=int(sys.argv[3]);t=time.time();tr=C.Trainer(im,lam,PID,**hp).fit(it,log=max(1,it//3));t1=time.time()-t
        d=tr.encode();t2=time.time()-t;t=time.time();x=C.decode(d);t3=time.time()-t;p=metrics.psnr_rgb(im,x)
        J=math.log(1e4*(10**(-p/10)+tr.lam*len(d)*8/tr.npx));LJ.append(J)
        print(f'{n} {lam:g} {len(d)} o {len(d)*8/tr.npx:.4f} bpp {p:.3f} dB lnJ {J:.4f} fit {t1:.0f}s total {t2:.0f}s dec {t3:.1f}s est {tr.info["estime"]:.0f} lat {tr.info["latents"]:.0f} groupes {tr.info["groupes"]}',flush=True)
print('moyenne lnJ %.4f'%np.mean(LJ))
