from outils import *
from torch.profiler import profile, ProfilerActivity
tr = C.Trainer(photo("t00"), 1e-3); tr.fit(20)
z = tr.z; [a.requires_grad_() for a in z]
P = [tr.th[k].requires_grad_() for k in tr.tun]
def pas():
    yq = []
    for y in tr.ys():
        y = M.soft_round(y, .2); yq.append(M.soft_round(y + torch.randn_like(y) * .2, .2))
    L = tr.loss(yq)[0]; torch.log(L + tr.net_penalty()).backward()
    for a in z + P: a.grad = None
for n in (30, 60):
    t = sync(); [pas() for _ in range(n)]; print("avant+arriere+poids ms", (sync() - t) / n * 1e3)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
    for _ in range(5): pas()
    sync()
print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=50))
print(p.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=40, max_shapes_column_width=70))
