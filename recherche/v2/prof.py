import sys,time;sys.path.insert(0,'.')
import torch
from lfcomp import model as M, train_prior as T
torch.backends.cudnn.benchmark=True
cfg=M.Config();th={k:v.requires_grad_() for k,v in M.init_theta(cfg,0,'cuda').items()}
ys=[torch.randn(8,cfg.nc(k),256>>k,256>>k,device='cuda').round().requires_grad_() for k in range(7)];l=torch.zeros(8,device='cuda')
def f():
    with torch.autocast('cuda',torch.bfloat16):
        mu,ls=M.entropy_params(th,cfg,ys,l);L=sum(M.laplace_bits(y,m,s).mean() for y,m,s in zip(ys,mu,ls))
    L.backward()
for _ in range(5): f()
from torch.profiler import profile,ProfilerActivity as A
with profile(activities=[A.CPU,A.CUDA],record_shapes=True) as p:
    for _ in range(3): f()
    torch.cuda.synchronize()
print(p.key_averages(group_by_input_shape=True).table(sort_by='self_cuda_time_total',row_limit=14,max_name_column_width=40,max_shapes_column_width=60))
