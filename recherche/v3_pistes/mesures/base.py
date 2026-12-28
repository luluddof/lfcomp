import sys,time,math,numpy as np,torch
sys.path[:0]=[r"../../..",r"../../../bench"]
_ac=torch.autocast
class AC(_ac):                       # bfloat16 est tres lent sur ce CPU : tout en float32
    def __init__(self,*a,**k): k["enabled"]=False; super().__init__(*a,**k)
torch.autocast=AC
import ctypes
k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=ctypes.c_void_p
k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()),0x4000)   # priorite basse
from PIL import Image
from lfcomp import codec, model as M
import metrics
torch.set_num_threads(6)
def crop(n,y=128,x=256,s=256):
    return np.array(Image.open(rf"../../../data/clic_dev/{n}.png").convert("RGB"))[y:y+s,x:x+s].copy()
