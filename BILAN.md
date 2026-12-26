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
AVIF garde l'avantage sur les textures fines et allongées, comme le bois.

## Conditions

- 1000 itérations par fichier : environ 150 s sur une RTX 4060 portable, avec des pauses car la carte chauffait.
- Décodage : environ 7 s, démarrage de Python compris. AVIF est beaucoup plus rapide.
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
- Les 12 tests passent.
- Sur 4 photos CLIC jamais vues, la v2.1 est 5,0 % plus petite que la v2 en PSNR, et 0,3 % en MS-SSIM.

## Ce qui a fait progresser la v2.1

- Un apprentissage plus long du même réseau, avec beaucoup plus d'extraits de photos : presque tout le gain.
- Un mélange adaptatif de prédicteurs pour écrire les données : -1,0 %, image identique.

Sans effet : réparer le réseau d'analyse, optimiser les arrondis symbole par symbole, un filtre après décodage.
Un réseau plus grand donnait peu après un apprentissage court.

## Limites

- L'apprentissage et le réglage ne minimisent que l'erreur quadratique (PSNR). Cela explique sans doute l'égalité en MS-SSIM.
- Le décodage sur un autre PC n'est pas testé. Les données sont lues en calcul entier, mais la synthèse finale
  utilise des nombres flottants : quelques valeurs peuvent changer de 1.
- `f(x, y)` décode toute l'image au chargement, puis lit la couleur au point demandé.
- Les fichiers de la v1 ne se lisent qu'avec le code de `archive_v1/`.

## Pistes

1. Ajouter un terme MS-SSIM au coût, pour l'encodage et pour l'apprentissage.
2. Des données par blocs ou des filtres allongés, pour les textures où AVIF gagne.
3. La quantification en treillis : environ -3 % en simulation seulement, sur la v1.

Résultats bruts : `bench/results/`. Recherche : `recherche/NOTES.md`.
Anciens bilans : `archive_v1/BILAN_v1.md` et `archive_v2/BILAN_v2.md`.
