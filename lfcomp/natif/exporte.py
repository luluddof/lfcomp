"""Ecrit les poids livres (d{pid}.npz, mix1.npz, tables entieres) dans un seul fichier plat pour le decodeur natif.

A lancer apres tout changement de d1, d2 ou mix1 : python -m lfcomp.natif.exporte
"""
import json
import os

import numpy as np


def exporte(pid, sortie):
    P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "priors")
    z, m = np.load(os.path.join(P, f"d{pid}.npz")), np.load(os.path.join(P, "mix1.npz"))
    c = json.loads(str(z["_cfg"]))
    assert c == dict(nh=48, fc=48, fd=2, gc=12, sc=[16, 32, 48, 48], sd=2, levels=7, kc=1)
    from lfcomp import entropy as E, model as M
    import torch
    out = [np.array([0x4C464333], "<i4")]
    def i16(*n):
        for k in n:
            assert z[k].dtype == np.int16, k
            out.append(z[k].astype("<i2"))
    def f32(*n):
        for k in n: out.append(z[k].astype(np.float64).astype("<f4"))
    for s in (1, 2, 3):
        i16(f"ent.in{s}", f"ent.inb{s}", f"ent.m0{s}", f"ent.mb0{s}", f"ent.m1{s}", f"ent.mb1{s}")
    for t in ("10", "21", "32", "33"): i16(f"ent.out{t}", f"ent.outb{t}")
    for s in range(4):
        i16(f"ar{s}.W1", f"ar{s}.b1", f"ar{s}.l1")
        if s: i16(f"ar{s}.X1", f"ar{s}.X2")
        i16(f"ar{s}.W2", f"ar{s}.b2", f"ar{s}.W3")
    i16("ar.o")
    for s in range(4):
        f32(f"syn.in{s}", f"syn.inb{s}")
        for i in "01":
            for x in "ab": f32(f"syn.r{i}{x}{s}", f"syn.rb{i}{x}{s}")
    f32("syn.up10", "syn.up21", "syn.up32", "syn.up33", "syn.out", "syn.lin", "syn.b", "up")
    l = torch.arange(-128, 128)
    out.append((torch.exp2(l.to(torch.float32) / 8) * M.step(M.LAM0)).numpy().astype("<f4"))
    for k in ("T", "SQ", "LG", "LB", "RE"):
        assert np.abs(m[k]).max() < 2**31; out.append(m[k].astype("<i4"))
    out += [E.EXPNEG.astype("<i4"), E.INV_SCALE.astype("<i4")]
    assert E.INV_SCALE.max() < 2**31
    with open(sortie, "wb") as f:
        for a in out: f.write(a.tobytes())
    print(sortie, os.path.getsize(sortie), {k: m[k].shape for k in m.files})


if __name__ == "__main__":
    for p in (1, 2): exporte(p, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"poids{p}.bin"))
