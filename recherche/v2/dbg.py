import sys;sys.path[:0]=['.','tests']
import torch,numpy as np
from test_codec import _image
from lfcomp import codec as C, model as M
for lam in (3e-4,1e-2):
    tr=C.Trainer(_image(),lam)
    print('init',[float(y.abs().max()) for y in tr.ys()],[bool(torch.isfinite(y).all()) for y in tr.ys()])
    ys=[torch.round(y) for y in tr.ys()]
    for amp in (True,False):
        with torch.no_grad(),torch.autocast('cuda',torch.bfloat16,enabled=amp):
            mu,ls=M.entropy_params(tr.th,tr.cfg,ys,tr.l)
        print(amp,[float(m.abs().max()) for m in mu],[float(m.abs().max()) for m in ls])
    for it in (1,5,20,40):
        t=C.Trainer(_image(),lam).fit(it,log=it);print(it,[float(y.abs().max()) for y in t.y])
