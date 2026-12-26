# LFComp (« luluddof's function compression ») : bilan du 25/12/2026

## Verdict

LFComp transforme une image en une fonction : un petit réseau et des données compactes.
Le décodeur appelle cette fonction pour refaire l'image.

- LFComp bat JPEG, WebP et JPEG XL en PSNR sur les 24 images Kodak.
- LFComp ne bat pas AVIF. Ses fichiers sont environ 24 % plus gros, à qualité égale.
- VVC n'est pas mesuré ici. Le son n'a pas de prototype.

## Taille de LFComp à qualité égale

Moyenne sur 24 images, 4 qualités par image, environ 0,13 à 1,04 bit par pixel.
Un nombre négatif veut dire que LFComp est plus petit.

| Codec | PSNR | MS-SSIM | Images gagnées par LFComp (PSNR) |
|---|---|---|---|
| JPEG 4:2:0 | -54 % | -40 % | 24 / 24 |
| JPEG 4:2:0, tables réglées pour le PSNR | -45 % | -43 % | 24 / 24 |
| JPEG XL | -37 % | -18 % | 24 / 24 |
| WebP, réglé pour le PSNR | -22 % | -20 % | 24 / 24 |
| HEVC 4:4:4 10 bits | +12 % | +14 % | 4 / 24 |
| AVIF 4:4:4 8 bits | +13 % | +15 % | 0 / 24 |
| AVIF 4:4:4 10 bits | +24 % | +25 % | 0 / 24 |

Contre AVIF 10 bits, l'écart va de +5 % (image 13, très détaillée) à +41 % (image 09).

## Conditions

- 1000 itérations par fichier, soit environ 55 s sur une RTX 4060 portable.
- Décodage : environ 4 à 6 s, démarrage de Python compris.
- Taille = octets du vrai fichier. L'image est décodée par un autre programme.
- Cinq images (03, 05, 07, 15, 23) ont servi au réglage. Sans elles, l'écart avec AVIF est +23 %.
- Le réseau de départ commun est livré avec le décodeur (2893 valeurs). Il n'est pas compté dans la
  taille des fichiers. Il n'a jamais vu l'image testée.
- JPEG XL ne vise pas le PSNR. La colonne MS-SSIM est plus juste pour lui.

## Idées testées

| Idée | Résultat |
|---|---|
| Réseau de départ commun | -17 à -19 % sur les petits fichiers, -2 à -5 % sur les moyens (2 images) |
| Mélange de prédicteurs adaptatifs | -0,6 à -0,9 % (octets réels, pas encore intégré) |
| Réseau qui apprend pendant la lecture, puis mélange | -0,8 à -1,1 %, trop lent |
| Autre loi de probabilité | -0,05 à -0,5 % |
| Quantification en treillis | environ -3 %, en simulation seulement |
| Recuit SGA, réseaux plus grands | pas de gain net |

## Limites

- Le réseau de départ commun est comparé avec et sans sur 2 images seulement, pas sur les 24.
- La fidélité du décodage sur un autre PC n'est pas testée. Les données sont lues en calcul entier,
  mais la synthèse finale utilise des nombres flottants.
- `f(x, y)` décode toute l'image au chargement, puis lit la couleur au point demandé.

## Pour réduire l'écart avec AVIF

1. Apprendre le réseau de départ sur beaucoup plus de photos (12 aujourd'hui), et à plusieurs qualités.
2. Comparer notre modèle, pièce par pièce, à Cool-chic 5.0. Ce codec de la même famille publie
   un résultat meilleur que VVC sur Kodak, avec 100 000 itérations.
3. Essayer la quantification en treillis.
4. Intégrer le mélange de prédicteurs, avec des tables entières.

## Commandes

```powershell
.venv\Scripts\python -m lfcomp encode photo.png photo.lfc --lam 1e-3 --iters 1000
.venv\Scripts\python -m lfcomp decode photo.lfc photo_decodee.png
.venv\Scripts\python -m lfcomp at photo.lfc 100 200
.venv\Scripts\python bench\summary.py --ref avif444_10b
```

`--lam` règle la qualité : 3e-4 donne une belle image, 1e-2 donne un petit fichier.
Résultats bruts : `bench/results/`. Recherche mathématique : `recherche/NOTES.md`.
