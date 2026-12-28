"""Tableaux tires de banc.json (sans carte graphique)."""
import json, os, numpy as np
R = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/banc.json"))
v = lambda n, p, l, it, g=0: R.get(f"{n}|{p}|{l}|{it}|{g}", {}).get("lnJ", np.nan)
for l in (0, 13):
    P = ("t00", "t03", "t05"); ref = np.array([v("dep_analyse", p, l, 1000) for p in P]); print("lambda", l, "reference analyse 1000 it :", ref.round(4))
    for d in ("dep_analyse", "dep_pyramide", "dep_regle", "dep_regle_doux"):
        for it in (100, 200, 300, 500, 1000):
            a = np.array([v(d, p, l, it) for p in P]) - ref
            if not np.isnan(a).all(): print(f"  {d:15s} {it:5d}  ecart {np.nanmean(a):+.4f}  {a.round(4)}  temps moyen", np.nanmean([R.get(f'{d}|{p}|{l}|{it}|0', {}).get('t', np.nan) for p in P]).round(1))
