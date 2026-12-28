"""Fichiers abimes : tronques, octets changes, en-tetes faux. abime.py DLL graine nombre
Les DLL garde_fin et garde_debut mettent une page interdite contre chaque tampon : tout acces dehors arrete le processus.
Un processus fils fait les essais ; le pere note tout arret anormal ou tout essai de plus de 20 s."""
import outil, natif, os, sys, glob, time, subprocess, struct, collections
import numpy as np
def cas(B, r):
    d = bytearray(B[r.integers(len(B))]); g = r.integers(9)
    if g == 0: d = d[:r.integers(0, len(d) + 1)]
    elif g == 1:
        for _ in range(r.integers(1, 6)): d[r.integers(len(d))] = r.integers(256)
    elif g == 2: d[r.integers(0, 9)] = r.integers(256)
    elif g == 3: struct.pack_into("<HHH", d, 3, *[int(x) for x in r.choice([0, 1, 2, 3, 7, 8, 9, 31, 33, 64, 127, 255, 400, 32767, 32768, 65535], 3)])
    elif g == 4: struct.pack_into("<bHHH", d, 2, int(r.integers(-128, 128)), int(r.integers(1, 300)), int(r.integers(1, 300)), int(r.integers(0, 65536)))
    elif g == 5: d[9:] = r.bytes(int(r.integers(0, 600)))
    elif g == 6: d[r.integers(9, len(d)):] = r.choice([b"\0", b"\xff", b"\x80"]) * int(r.integers(1, 400))
    elif g == 7: d[9:12] = r.bytes(3)                                # drapeaux des poids
    else: d[0] = 0xC7 if d[0] == 0xC6 else 0xC6
    return int(g), bytes(d)
def base():
    F = [q for q in sorted(glob.glob(os.path.join(outil.TMP, "*.lfc"))) if os.path.getsize(q) < 12000]
    if os.environ.get("GROS"): F = [os.path.join(outil.LFC, f + ".lfc") for f in outil.FICH] + glob.glob(os.path.join(outil.TMP, "v2r_*.lfc"))
    return [open(q, "rb").read() for q in F]
if __name__ == "__main__":
    nom, graine, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if len(sys.argv) == 5:                                           # fils
        B = base(); C = collections.Counter(); tm = 0
        for i in range(int(sys.argv[4]), n):
            g, d = cas(B, np.random.default_rng([graine, i])); print("c", i, flush=True); t = time.perf_counter()
            q, _ = natif.decode(d, 1 + i % 3, nom, lim=512 << 20, brut=True); t = time.perf_counter() - t
            C[g, q] += 1
            if t > tm: tm = t; print("t", i, g, q, len(d), d[:9].hex(), f"{t:.2f}", flush=True)
        print("b", dict(C), flush=True)
    else:
        i0 = 0; morts = 0; t0 = time.time()
        while i0 < n and time.time() - t0 < 95:
            L = os.path.join(outil.TMP, f"abime_{nom}_{graine}.txt")
            with open(L, "w") as f:
                p = subprocess.Popen([sys.executable, __file__, nom, str(graine), str(n), str(i0)], stdout=f, stderr=f)
                der = -1; td = time.time(); motif = ""
                while p.poll() is None:
                    time.sleep(.2); T = open(L).read(); k = T.count("\nc ") + 1
                    if k != der: der, td = k, time.time()
                    if time.time() - td > (20 if k > 1 else 70): motif = "TROP LONG"; subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True); p.wait()
                    if time.time() - t0 > 95: motif = "temps total atteint"; subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True); p.wait()
            T = open(L).read().splitlines(); vus = [int(x[2:]) for x in T if x.startswith("c ")]
            print("\n".join([x for x in T if x[:2] in ("t ", "b ")][-2:]))
            if p.returncode == 0: i0 = n; break
            print("ARRET", nom, graine, "cas", vus[-1] if vus else "?", "code", hex(p.returncode & 0xffffffff), motif, [x for x in T if x[:2] not in ("c ", "t ", "b ")][-3:], flush=True)
            if motif == "temps total atteint": i0 = vus[-1] if vus else i0; break
            morts += 1; i0 = vus[-1] + 1 if vus else n
        print("BILAN", nom, "graine", graine, "cas faits", i0, "arrets anormaux", morts, f"{time.time()-t0:.0f} s")
