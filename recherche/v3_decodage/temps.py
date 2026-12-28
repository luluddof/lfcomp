"""Temps, original et natif alternes dans la meme serie. temps.py [repetitions] : mediane [minimum - maximum] en ms."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import outil, natif, time, sys, subprocess, ctypes, numpy as np
import torch
from lfcomp import codec as C
torch.set_num_threads(6)
R = int(sys.argv[1]); FF = ["kodim05_0.0003", "kodim05_0.001", "kodim13_0.0003", "kodim19_0.001", "kodim08_0.003", "kodim20_0.01"]
exe = os.path.join(natif.ICI, "lfcdec.exe"); so = os.path.join(outil.TMP, "x.ppm"); ICI = os.path.dirname(os.path.abspath(__file__))
def lance(a):
    t = time.perf_counter(); p = subprocess.Popen(a, creationflags=0x4000, cwd=ICI)
    ctypes.windll.kernel32.SetProcessInformation(ctypes.c_void_p(int(p._handle)), 4, ctypes.byref(outil._q), ctypes.sizeof(outil._q))
    assert p.wait() == 0; return time.perf_counter() - t
def m(L): return f"{np.median(L)*1e3:5.0f} [{min(L)*1e3:4.0f} - {max(L)*1e3:4.0f}]"
C.decode(outil.lire(FF[0])); natif.decode(outil.lire(FF[0]))
T = {}
for i in range(R):
    for f in FF:
        d = outil.lire(f); q = os.path.join(outil.LFC, f + ".lfc")
        E = [("original", lambda: C.decode(d)), ("DLL 6 fils", lambda: natif.decode(d, 6)), ("DLL 1 fil", lambda: natif.decode(d, 1)), ("programme", None)]
        for n, g in E[i % 4:] + E[:i % 4]:
            if g is None: v = lance([exe, q, so, "6"])
            else: t = time.perf_counter(); g(); v = time.perf_counter() - t
            T.setdefault((f, n), []).append(v)
print(f"{'fichier':16s}" + "".join(f"{n:>24s}" for n, _ in E) + "   rapport original/DLL 6 (paire a paire, mediane)")
for f in FF: print(f"{f:16s}" + "".join(f"{m(T[f, n]):>24s}" for n, _ in E) + f"   {np.median(np.array(T[f, 'original']) / np.array(T[f, 'DLL 6 fils'])):.1f}", flush=True)
P = os.path.join(outil.RAC, ".venv", "Scripts", "python.exe"); q = os.path.join(outil.LFC, "kodim05_0.001.lfc"); A, B = [], []
for i in range(max(5, R // 2)):
    A.append(lance([P, "-c", f"import outil; from lfcomp import codec; codec.decode(open(r'{q}','rb').read())"])); B.append(lance([P, "-c", f"import outil, natif; natif.decode(open(r'{q}','rb').read())"]))
print("Python lance a froid, kodim05_0.001 : original", m(A), "| natif", m(B), "\nFINI")
