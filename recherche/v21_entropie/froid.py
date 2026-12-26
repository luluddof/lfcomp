import time; t = [time.time()]
import sys
from codec21 import *
torch.set_num_threads(2); t.append(time.time()); v = sys.argv[1]; p = sys.argv[2]
r = parse(open(os.path.join(ICI, "cache", p + ".lf21"), "rb").read()) if v == "v21" else C.parse(open(os.path.join(DOS, p + ".lfc"), "rb").read())
t.append(time.time()); image(r); t.append(time.time())
print(v, p, "imports %.1f  lecture %.1f  synthese %.1f  total %.1f s" % (*np.diff(t), t[-1] - t[0]))
