# LFComp (« luluddof's function compression ») : bilan de la v2.1, 26/12/2026

## Verdict

LFComp transforme une image en une fonction : des données compactes, lues par un réseau.
Le décodeur appelle cette fonction pour refaire l'image.

- **LFComp v2.1 passe devant AVIF 10 bits sur Kodak en PSNR.** Ses fichiers sont 4,2 % plus petits en moyenne,
  et il gagne sur 18 images sur 24.
- **Environ la moitié de cette avance vient de l'en-tête des fichiers AVIF** (289 octets). Sans cet en-tête,
  l'avance est de 1,9 % et LFComp gagne sur 14 images sur 24. L'écart est petit : l'erreur type est de 1,2 point.
- **En MS-SSIM, une mesure plus proche de l'œil, c'est une égalité** : -0,4 %, ou +2,1 % sans l'en-tête AVIF.
- La v2.1 fait des fichiers 5,5 % plus petits que la v2 en PSNR (24 images sur 24), et 1,6 % en MS-SSIM (16 sur 24).
- **AVIF est réglé ici pour le PSNR.** Contre AVIF réglé pour l'œil (`tune=iq`), sur 6 images seulement, LFComp est
  8,7 % plus gros en MS-SSIM, mais 11,6 % plus petit en VMAF-neg et 11,9 % en XPSNR. Les mesures se contredisent :
  on ne peut pas dire qui gagne pour l'œil. Mesures : `recherche/v3_pistes/`.
- LFComp est beaucoup plus lent qu'AVIF. VVC n'est pas mesuré ici. Le son n'a pas de prototype.

## Taille de LFComp v2.1 à qualité égale (Kodak)

BD-rate moyen sur 24 images, 4 qualités par image, de 0,12 à 0,92 bit par pixel en moyenne.
Un nombre négatif veut dire que LFComp est plus petit.

| Codec | PSNR | MS-SSIM | Images gagnées par LFComp (PSNR) |
|---|---|---|---|
| JPEG 4:2:0 | -64 % | -50 % | 24 / 24 |
| JPEG 4:2:0, tables réglées pour le PSNR | -56 % | -53 % | 24 / 24 |
| JPEG XL | -50 % | -34 % | 24 / 24 |
| WebP, réglé pour le PSNR | -39 % | -36 % | 24 / 24 |
| AVIF 4:2:0 8 bits | -17 % | -15 % | 24 / 24 |
| HEVC 4:4:4 10 bits | -14 % | -10 % | 24 / 24 |
| AVIF 4:4:4 8 bits | -12 % | -8 % | 23 / 24 |
| **AVIF 4:4:4 10 bits, le plus lent** | **-4,2 %** | **-0,4 %** | **18 / 24** |
| AVIF 10 bits, sans compter son en-tête | -1,9 % | +2,1 % | 14 / 24 |
| LFComp v2 | -5,5 % | -1,6 % | 24 / 24 |
| LFComp v1 | -22 % | -20 % | 24 / 24 |

Contre AVIF 10 bits, l'écart va de -17 % (image 17) à +7,5 % (image 08).
LFComp est le plus faible sur les très petits fichiers, pour quelques images à textures denses. À 0,12 bit par pixel
et sans l'en-tête AVIF, ses fichiers sont 2,5 % plus gros en moyenne, et 25 à 32 % plus gros sur les images 01 et 02.

## Conditions

- 1000 itérations par fichier : environ 150 s sur une RTX 4060 portable, avec des pauses car la carte chauffait.
- **Encodeur rapide ajouté le 28/12/2026** (`lfcomp/rapide.py`) : 77 s pour la commande complète, contre 156 s avec l'ancien
  (4 paires alternées sur 2 photos CLIC, PC chargé, pauses non comptées). La qualité est la même au hasard du réglage près.
  Les résultats Kodak ci-dessus viennent de l'ancien encodeur : ils n'ont pas été refaits.
- Décodage pendant la mesure Kodak : environ 7 s, démarrage de Python compris, sur un PC chaud.
- **Décodeur rapide ajouté le 27/12/2026** (`lfcomp/natif/`, Rust) : 0,6 s pour la commande complète, contre 4,7 s avec
  l'ancien (médianes de 3 essais, kodim05). Même format, mêmes données lues. L'image diffère de l'ancien décodeur
  de 0 à 18 valeurs sur 1,2 million, toujours de 1. Les 96 fichiers Kodak gardent le même PSNR. AVIF reste plus rapide.
- Taille = octets du vrai fichier. L'image est décodée par un autre programme.
- Le décodeur contient 614 170 poids (1,14 Mo) et une petite table (35 Ko). Ils ne sont pas comptés dans les fichiers.
- Ces réseaux sont appris sur 585 photos CLIC. Kodak n'a servi ni à l'apprentissage ni aux réglages.
  Les paires d'images les plus ressemblantes ont été regardées : ce sont des photos différentes.
- Les deux types de fichiers sont mesurés en entier. LFComp n'a que quelques octets d'en-tête : cela compte
  surtout pour les petits fichiers (5 % du fichier à 0,12 bit par pixel).
- JPEG XL ne vise pas le PSNR. La colonne MS-SSIM est plus juste pour lui.
- La mesure Kodak s'est arrêtée une fois (recul de l'horloge de Windows), puis elle a repris au fichier suivant.

## Vérifications

- Les 96 tailles du tableau sont celles des fichiers. 6 fichiers décodés de nouveau donnent le même PSNR.
- Les 54 tests passent, dont 600 fichiers abîmés ouverts sans plantage.
- Sur 4 photos CLIC jamais vues, la v2.1 est 5,0 % plus petite que la v2 en PSNR, et 0,3 % en MS-SSIM.

## Ce qui a fait progresser la v2.1

- Un apprentissage plus long du même réseau, avec beaucoup plus d'extraits de photos : presque tout le gain.
- Un mélange adaptatif de prédicteurs pour écrire les données : -1,0 %, image identique.

Sans effet, mesuré après la v2.1 : partir d'un λ plus faible, ou faire 4000 itérations, sur les petits fichiers (3 photos).
Trop coûteux : 300 itérations au lieu de 1000 donnent des fichiers environ 1,6 % plus gros ; 500 itérations, environ 0,7 %.

Sans effet : réparer le réseau d'analyse, optimiser les arrondis symbole par symbole, un filtre après décodage.
Un réseau plus grand donnait peu après un apprentissage court.

## Mode œil (ajouté le 28/12/2026)

`encode --oeil` ajoute une part de MS-SSIM au coût de l'encodeur. Le format et le décodeur ne changent pas.
Écart de taille à qualité égale contre le mode normal, sur 8 photos CLIC de réglage et 4 λ (négatif = plus petit) :

| Mesure | Écart (erreur type) | Photos gagnées |
|---|---|---|
| MS-SSIM (elle sert de coût, elle ne juge donc pas) | -9,6 % (1,3) | 8 / 8 |
| VMAF-neg | -4,0 % (1,9) | 8 / 8 |
| XPSNR | -0,2 % (0,5) | 4 / 8 |
| PSNR | +0,6 % (0,2) | 1 / 8 |

- Le gain en VMAF-neg vient en grande partie d'une photo de ciel étoilé (-17 %). Les autres gagnent 0,6 à 3,7 %.
- La force 0,003 a été choisie sur 4 de ces photos, puis confirmée sur les 4 autres. Ce mode n'est pas mesuré sur Kodak.
- Personne n'a comparé les images à l'aveugle. Détails : `recherche/v3_oeil/RAPPORT.md`.

## Limites

- L'apprentissage et le réglage ne minimisent que l'erreur quadratique (PSNR). Cela explique sans doute l'égalité en MS-SSIM.
- Le décodage sur un autre PC n'est pas testé. Le décodeur rapide donne la même image quel que soit le nombre de fils,
  et cela devrait rester vrai sur un autre PC. Il demande Windows et AVX2. Ailleurs, l'ancien décodeur prend le relais.
- `f(x, y)` décode toute l'image au chargement, puis lit la couleur au point demandé.
- Les fichiers de la v1 ne se lisent qu'avec le code de `archive_v1/`.

## Pistes

Le plan détaillé de la v3 est dans `recherche/v3_pistes/PLAN.md`. En résumé :

1. Fait : plusieurs mesures proches de l'œil (`bench/oeil.py`) et un « mode œil » dans l'encodeur.
2. Réapprendre plus longtemps, avec la très haute qualité, et essayer plusieurs décodeurs spécialisés.
3. Des données par blocs avec de grands filtres, si l'étape 2 ne suffit pas pour les textures denses à bas débit.

Résultats bruts : `bench/results/`. Recherche : `recherche/NOTES.md`.
Anciens bilans : `archive_v1/BILAN_v1.md` et `archive_v2/BILAN_v2.md`.
