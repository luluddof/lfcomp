"""Sans carte graphique : encode d'origine contre encodage.encode, octet par octet, puis decodage. Morceaux 65x97."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["NUMBA_NUM_THREADS"] = "2"
from rapide import *
import encodage
torch.set_num_threads(2)
for n, li in (("t00", 0), ("t05", 6), ("t03", 13)):
    tr = Rapide(photo(n)[100:165, 200:297], M.lam_of(li), device="cpu", graphe=False); tr.fit(10)
    if tr.hp["tune"]:                     # ecarts plus grands, pour avoir des plans non vides
        with torch.no_grad():
            for k in tr.tun: tr.th[k] = tr.base[k] + 6 * (tr.th[k] - tr.base[k])
    p0, p1 = C.Trainer.quantize(tr)[1], encodage.quant.quantize(tr)[1]
    a, b = tr.encode(), encodage.encode(tr); im = C.decode(b)
    print(n, li, "groupes", len(p0), len(p1), "octets", len(a), len(b), "identiques", a == b, "format", hex(b[0]), "decode egal", (im == C.decode(a)).all(),
          "psnr decode %.2f" % (-10 * np.log10(((im / 255. - tr.x[0].permute(1, 2, 0).numpy()) ** 2).mean())), flush=True)
