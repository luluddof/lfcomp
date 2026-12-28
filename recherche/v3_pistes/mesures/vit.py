import sys,time,numpy as np,torch
sys.path[:0]=[r"../../..",r"../../../bench"]
from PIL import Image
from lfcomp import codec
torch.set_num_threads(4)
im=np.array(Image.open(r"../../../data/clic_dev/t03.png").convert("RGB"));print(im.shape)
a=im[256:512,256:512]
t=time.time(); tr=codec.Trainer(a,1e-3,device="cpu"); print("init",time.time()-t)
t=time.time(); tr.fit(10,log=10); print("10 it",time.time()-t)
