"""point de reprise -> fichiers livres : priors/d<N>.npz (decodeur) et e<N>.pt (encodeur)."""
import sys, os, json, glob;sys.path.insert(0, '.')
import torch
from lfcomp import model as M, codec as C
from lfcomp.analysis import Analysis
ck, pid = sys.argv[1], sys.argv[2]
c = torch.load(ck, map_location='cpu', weights_only=False)
cfg = M.Config(**c['cfg']); e = c['ema']; names = list(cfg.shapes())
os.makedirs('lfcomp/priors', exist_ok=True)
imgs = ['clic_train/' + os.path.basename(f) for f in sorted(glob.glob('data/clic_train/*.png'))]
C.save_prior(f'lfcomp/priors/d{pid}.npz', cfg, dict(zip(names, e)), imgs)
net = Analysis(cfg); sd = dict(zip([n for n, _ in net.named_parameters()], e[len(names):]))
torch.save({k: v.half() for k, v in sd.items()}, f'lfcomp/priors/e{pid}.pt')
print('pas', c['i'], 'poids', sum(x.numel() for x in e[:len(names)]), [os.path.getsize(f'lfcomp/priors/{f}') for f in (f'd{pid}.npz', f'e{pid}.pt')])
print('max |poids entropie|', max(float(v.abs().max()) for k, v in zip(names, e) if k.startswith(('ent', 'ar'))))
