from base import *
a=crop("t03"); t=time.time(); tr=codec.Trainer(a,1e-3,device="cpu"); print("init",time.time()-t,flush=True)
for n in (10,30):
    t=time.time(); tr.fit(n,log=0); print(n,"it",time.time()-t,flush=True)
    for z in tr.z: z.requires_grad_()
