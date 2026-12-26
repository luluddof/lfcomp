"""Range les latents, mu (1/32) et indices d'echelle de chaque fichier, dans l'ordre de decodage."""
from outil import *
import struct, time, torch
from lfcomp import codec as C, entropy as E, model as M
torch.set_num_threads(2)
for im in DEV + VAL:
    for la in LAMS:
        data = open(os.path.join(DOS, f"{im}_{la}.lfc"), "rb").read()
        t = time.time(); cfg, th, ys, mus, lss, li = C.parse(data); t = time.time() - t
        _, pid, _, w, h, amax = struct.unpack(C.HEAD, data[:struct.calcsize(C.HEAD)])
        n, mu, si, g = [], [], [], []
        for k in range(cfg.levels - 1, -1, -1):
            for c in range(cfg.nc(k)):
                n.append(ys[k][0, c].numpy().ravel()); mu.append(mus[k][0, c].numpy().ravel() * 32)
                si.append((lss[k][0, c].numpy().ravel() + 5) * 8); g.append((k, c, *ys[k].shape[-2:]))
        n, mu, si = (np.round(np.concatenate(v)).astype(np.int64) for v in (n, mu, si))
        i = 0; bits = []
        for k, c, hh, ww in g:
            s = slice(i, i + hh * ww); i += hh * ww
            f = np.array([E._cdf(a + 1, m, E.INV_SCALE[q], amax, E.EXPNEG) - E._cdf(a, m, E.INV_SCALE[q], amax, E.EXPNEG) for a, m, q in zip(n[s], mu[s], si[s])])
            bits.append(22 - np.log2(f))
        br = C.BitReader(data[struct.calcsize(C.HEAD):]); ks = [(k, br.get(4), br.get(7)) for k in M.tunable(cfg) if br.get(1)]
        head = struct.calcsize(C.HEAD) + (br.p + 7) // 8
        body = len(data) - head; bits = np.concatenate(bits)
        # octets de poids : ecarts recodes avec leur echelle
        _, base = C.load_prior(pid); wb = 0
        for k, q, s in ks:
            wb += E.laplace_bits(np.round(((th[k].double() - base[k].double()) * 2 ** q).numpy()).astype(np.int64).ravel(), s, None, C.NET_AMAX) / 8
        lat = bits.sum() / 8
        np.savez_compressed(os.path.join(ICI, "cache", f"{im}_{la}.npz"), n=n, mu=mu, si=si, g=np.array(g), amax=amax, li=li, total=len(data), bits=bits.astype(np.float32), wb=wb, head=head)
        print(f"{im} {la:6s} {w}x{h} total {len(data):6d} entete {head} poids {wb:5.0f} latents {lat:8.1f} surcout codeur {body - wb - lat:+.1f} o ; amax {amax} ; {len(ks)} groupes ; parse {t:.1f}s", flush=True)
