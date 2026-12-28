# Plan de LFComp v3 (28/12/2026)

But : des fichiers plus petits, avec le moins de perte possible. L'ouverture doit rester sous 1 s.
Les gains annoncés sont des **estimations** (voir `compression.md` et `qualite.md`). Ils ne s'additionnent pas forcément.

## Déjà fait

- Ouverture : 4,7 s -> 0,6 s (`lfcomp/natif/`).
- Création : environ 2 fois plus rapide, sans perte visible (`lfcomp/rapide.py`).

- Étape 1 : `bench/oeil.py` donne VMAF-neg et XPSNR, et crée les références AVIF `tune=iq` et `tune=psnr`.
- Étape 2 : mode œil (`lfcomp/oeil.py`, `encode --oeil`). Critère atteint avec β = 0,003 : MS-SSIM -9,6 %, VMAF-neg -4,0 %,
  XPSNR -0,2 %, PSNR +0,6 % sur `t00` à `t07`. Voir `recherche/v3_oeil/RAPPORT.md`.

## Fermé par la mesure

| Piste | Résultat |
|---|---|
| 300 itérations au lieu de 1000 | fichiers environ 1,6 % plus gros, même avec un bon départ une perte reste |
| Meilleur réseau d'analyse | gagne peu d'itérations |
| Lambda croissant, ou 4000 itérations, à bas débit | pas de gain net sur 3 photos |
| Fichier en deux flux séparés | lecture 9 % plus rapide au mieux, plus lente avec peu de fils |

Conséquence : le retard sur AVIF pour les très petits fichiers vient sans doute du décodeur ou du format.
Les pistes qui changent le décodeur passent donc devant.

## Étapes, dans l'ordre

| Étape | Essai | Gain estimé | Continuer si |
|---|---|---|---|
| 1. Mieux mesurer | Ajouter VMAF-neg, XPSNR et AVIF `tune=iq` à `bench/` | aucun, mais nécessaire | toujours |
| 2. Mode œil | Coût MSE + β(1 - MS-SSIM) dans l'encodeur seul ; format inchangé | 3 à 8 % en MS-SSIM, PSNR un peu moins bon | VMAF-neg et XPSNR ne baissent pas |
| 3. Réapprendre | Plus d'extraits différents ; Adam contre SOAP ; même durée pour chaque bras | 0,5 à 2 % | gain net face au témoin |
| 4. Décodeurs spécialisés | Affiner le décodeur sur 2 groupes de photos ; garder le meilleur par image | 1 à 3 % | plus de 1 % face au témoin |
| 5. Très haute qualité | Lambda jusqu'à 3e-6, puis chrominance en pleine résolution | ouvre la plage 40-50 dB | AVIF n'est plus devant à 45 dB |
| 6. Données par blocs, grands filtres | Une grille 1/8 de 16 canaux ajoutée au décodeur actuel, 3000 pas | 2 à 6 %, risqué | lnJ baisse de plus de 0,01 |

Les étapes 1 et 2 sont faites (28/12/2026). Les étapes 3 à 6 demandent des heures de carte graphique.
Faire les petits essais 3, 4 et 6 d'abord, puis **un seul** long apprentissage avec ce qui a gagné.

En dernier : treillis (0,5 à 1,5 %, difficile), moindres carrés (décodage plus lent), dictionnaire de motifs.

## Règles

- Choix sur `t00` à `t07` seulement. Les photos `v18` à `v23` servent une fois, à la fin. Kodak ne sert jamais à choisir.
- Un essai a toujours un témoin de même durée. Un gain sous 0,002 de lnJ n'est pas un gain.
- Une mesure qui sert de coût ne sert pas de juge.
- `codec.Trainer.pause = Guard()` dans tout nouveau banc, car la carte chauffe vite.
- Le son reste un projet à part, sans prototype.
