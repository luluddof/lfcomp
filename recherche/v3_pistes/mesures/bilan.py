import csv,sys,collections,numpy as np
sys.path.insert(0,r"../../../bench")
from metrics import bd_rate,courbe_propre
from scipy.interpolate import PchipInterpolator as P
d=collections.defaultdict(list)
import glob
for f in glob.glob("oeil*.csv"):
    for r in csv.reader(open(f)): d[r[0],r[1]].append([float(x) for x in r[3:]])
IM=["kodim%02d"%i for i in (1,4,7,10,13,16)]; N=["psnr","msssim","vmafneg","xpsnr_y","xpsnr_yuv"]
print(len(IM),{k[1]:0 for k in d}.keys(), sum(map(len,d.values())))
for ent in (0,289):
    print("--- en-tete AVIF retire :",ent)
    for ref in ("avif_psnr","avif_iq"):
        for j,n in enumerate(N):
            v=[]
            for i in IM:
                a,b=np.array(d[i,ref]),np.array(d[i,"lfcomp21"])
                v.append(bd_rate(a[:,0]-ent,a[:,2+j],b[:,0],b[:,2+j])[0])
            v=np.array(v,float); print(f"{ref:17s} {n:9s} {v.mean():+6.1f}  err {v.std(ddof=1)/len(v)**.5:4.1f}  gagne {(v<0).sum()}/{len(v)}")
# par lambda : ecart de taille au point LFComp
for ref in ("avif_psnr","avif_iq"):
    for n in ("msssim","vmafneg","xpsnr_yuv"):
        j=N.index(n); o=[]
        for li in range(4):
            v=[]
            for i in IM:
                a=np.array(d[i,ref]); b=np.array(sorted(d[i,"lfcomp21"]))[li]
                r,q=courbe_propre(a[:,0],a[:,2+j])
                if q[0]<=b[2+j]<=q[-1]: v.append(100*(b[0]/np.exp(P(q,np.log(r))(b[2+j]))-1))
            o.append(f"{np.mean(v):+.1f} ({len(v)})" if v else "-")
        print(ref,n,"petit->gros",o)
