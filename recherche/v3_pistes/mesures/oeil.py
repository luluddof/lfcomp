"""Mesures VMAF-neg / XPSNR / MS-SSIM / PSNR sur les fichiers existants et sur AVIF regle pour l'oeil. CPU."""
import glob, sys, os, csv, subprocess, tempfile, re, ctypes, io
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[v]="2"
R=r"../../.."; sys.path[:0]=[R,R+"/bench"]; sys.dont_write_bytecode=True
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed
from metrics import psnr_rgb, ms_ssim_rgb
from ref_codecs import rgb_vers_yuv, yuv_vers_rgb
W=r"ffmpeg"
IM=["kodim%02d"%i for i in (1,4,7,10,13,16,19,22)]
OUT="oeil.csv"
def run(a,exe=None):
    # tout passe par des fichiers : les tubes se bloquaient
    with tempfile.TemporaryFile() as e:
        r=subprocess.run([exe or W,"-hide_banner","-nostdin",*a],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=e,timeout=300)
        e.seek(0); t=e.read().decode(errors="replace")
    if r.returncode: raise RuntimeError(t[-600:])
    return t
def mes(src,dec):
    with tempfile.TemporaryDirectory() as d:
        a,b=os.path.join(d,"a.png"),os.path.join(d,"b.png")
        Image.fromarray(src).save(a); Image.fromarray(dec).save(b)
        f="[0]format=yuv444p[x];[1]format=yuv444p[y];[x][y]"
        t=run(["-i",b,"-i",a,"-lavfi",f+"libvmaf=model=version=vmaf_v0.6.1neg:n_threads=1","-f","null","-"])
        v=float(re.search(r"VMAF score: ([\d.]+)",t)[1])
        t=run(["-i",b,"-i",a,"-lavfi",f+"xpsnr","-f","null","-"])
        m=re.search(r"XPSNR\s+y: ([\d.]+)\s+u: ([\d.]+)\s+v: ([\d.]+)",t); y,u,w=map(float,m.groups())
    return psnr_rgb(src,dec),ms_ssim_rgb(src,dec),v,y,(6*y+u+w)/8
def avif(im,tune,crf):
    src=np.asarray(Image.open(f"{R}/data/kodak/{im}.png").convert("RGB")); h,w=src.shape[:2]
    brut=b"".join(p.tobytes() for p in rgb_vers_yuv(src,"bt601",10,True))
    tags=["-color_range","pc","-colorspace","smpte170m","-color_primaries","bt709","-color_trc","iec61966-2-1"]
    with tempfile.TemporaryDirectory() as d:
        f,yi,yo=(os.path.join(d,x) for x in ("x.avif","i.yuv","o.yuv"))
        open(yi,"wb").write(brut)
        import imageio_ffmpeg
        exe=imageio_ffmpeg.get_ffmpeg_exe() if tune=="psnr" else W      # meme programme que la reference du projet
        us=[] if tune=="psnr" else ["-usage","allintra"]
        run(["-loglevel","error","-y","-f","rawvideo","-pix_fmt","yuv444p10le",*tags,"-s",f"{w}x{h}","-i",yi,"-frames:v","1","-c:v","libaom-av1",
             "-still-picture","1",*us,"-cpu-used","0","-crf",str(crf),"-b:v","0","-threads","1","-row-mt","0",*tags,"-aom-params",f"tune={tune}:sb-size=64","-f","avif",f],exe)
        n=os.path.getsize(f)
        run(["-loglevel","error","-y","-threads","1","-i",f,"-f","rawvideo","-pix_fmt","yuv444p10le",yo]); out=open(yo,"rb").read()
    pl=np.frombuffer(out,np.uint16).reshape(3,h,w)
    return [im,"avif_"+tune,crf,n,n*8/h/w,*mes(src,yuv_vers_rgb(pl,"bt601",10,True))]
def lfc(im,l):
    import torch; torch.set_num_threads(2)
    from lfcomp import codec
    b=open(f"{R}/bench/results/lfc/lfcomp21_1000/{im}_{l}.lfc","rb").read()
    src=np.asarray(Image.open(f"{R}/data/kodak/{im}.png").convert("RGB")); h,w=src.shape[:2]
    return [im,"lfcomp21",l,len(b),len(b)*8/h/w,*mes(src,codec.decode(b))]
def bas():
    k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=ctypes.c_void_p
    k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()),0x20)
if __name__=="__main__":
    fait={tuple(r[:3]) for f in glob.glob("oeil*.csv") for r in csv.reader(open(f))}
    J=[(lfc,(i,l)) for i in IM for l in ("0.0003","0.001","0.003","0.01")]
    J+=[(avif,(i,t,c)) for i in IM[:6] for t,cs in (("psnr",(54,48,42,35,29)),("iq",(58,52,46,40,33))) for c in cs]
    J=[j for j in J if (j[1][0],"lfcomp21" if j[0] is lfc else "avif_"+j[1][1],str(j[1][-1])) not in fait]
    k=int(sys.argv[1]); bas()                  # 3 programmes separes, sans multiprocessing
    import time
    for a,b in J[k::2]:
        t=time.time()
        try: r=a(*b)
        except Exception as e: print("ERREUR",b,repr(e)[-400:],flush=True); continue
        with open(f"oeil_{k}.csv","a",newline="") as fh: csv.writer(fh).writerow(r)
        print(r,round(time.time()-t),"s",flush=True)
