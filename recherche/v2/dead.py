import sys;sys.path.insert(0,'.')
import torch,numpy as np
from lfcomp import codec as C
cfg,th=C.load_prior(1);net=C.load_analysis(1,cfg,'cpu')
print({k:round(float(v.abs().mean()),4) for k,v in net.named_parameters() if 'out' in k or k.startswith('inp') and 'weight' in k})
print({k:round(float(v.abs().mean()),4) for k,v in th.items() if v.dim()==4})
