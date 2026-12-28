# Mode œil : MS-SSIM dans le coût de l'encodeur (28/12/2026)

Coût : D = c · (MSE + β · (1 - MS-SSIM)). Le facteur c est calculé une fois par image, pour que D vaille la MSE au départ :
la taille reste proche pour un même λ. Format et décodeur inchangés. Code : `lfcomp/oeil.py`.

## Résultat

BD-rate contre β = 0. λ : 3e-4, 1e-3, 3e-3, 1e-2. 1000 itérations. Négatif = plus petit. Entre parenthèses : l'erreur type.

| β | Photos | PSNR | MS-SSIM (coût) | VMAF-neg (juge) | XPSNR (juge) |
|---|---|---|---|---|---|
| **0,003** | 8 | +0,6 % (0,2) | -9,6 % (1,3) | -4,0 % (1,9) | -0,2 % (0,5) |
| 0,01 | 8 | +3,3 % (0,7) | -17,3 % (2,1) | -5,1 % (2,9) | +1,5 % (1,1) |
| 0,03 | 4 | +10,1 % (2,2) | -23,5 % (4,1) | -5,6 % (7,5) | +8,8 % (3,3) |

- Choix sur t00, t02, t05, t07, puis contrôle sur t01, t03, t04, t06. Sur ces 4 dernières, β = 0,003 donne
  +0,7 / -9,2 / -2,4 / -0,7 %.
- β = 0,003 est la force conseillée : VMAF-neg gagne 8 fois sur 8 et XPSNR ne baisse pas (critère du plan).
- β = 0,01 est possible si seul l'œil compte : XPSNR perd un peu.

## Contre AVIF, sur ces mêmes 8 photos

| β = 0,003 contre | PSNR | MS-SSIM | VMAF-neg | XPSNR |
|---|---|---|---|---|
| AVIF `tune=psnr` | -15,8 % | -22,8 % | -15,2 % | -13,8 % |
| AVIF `tune=iq` | -30,1 % | -13,9 % | -20,9 % | -23,4 % |

**Ne pas citer ces chiffres comme le résultat de LFComp** : ce sont les photos de réglage, et l'avance y est plus grande que sur
Kodak (-4,2 % en PSNR). Il faut mesurer `v18` à `v23`, puis Kodak, à la fin de la v3.

## Contrôles

- MS-SSIM du coût = `bench/metrics.py` à 3e-6 près, même dans un bloc en bfloat16.
- β = 0 : mêmes octets qu'avant, avec l'encodeur rapide et avec l'ancien (calcul déterministe, une photo, 30 itérations).
- Extraits de t02 et t07 regardés à λ 3e-3 : un peu plus de texte pâle et d'étoiles. L'écart est petit.

## Limites

- Le gain en VMAF-neg vient beaucoup de t07 (ciel étoilé, -17 %). Les 7 autres photos : -0,6 à -3,7 %.
- SSIMULACRA 2 et l'avis à l'aveugle manquent.
- Une image de moins de 176 points de côté revient au mode normal, avec un avertissement.

Refaire : `cree.py` (carte graphique, environ 2 min par fichier quand la carte est chaude), puis `juge.py`. Données : `oeil.csv`.
