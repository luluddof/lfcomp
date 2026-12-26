# LFComp (« luluddof's function compression ») : bilan du 26/12/2026

## Verdict

LFComp transforme une image en une fonction : des données compactes, lues par un réseau.
Le décodeur appelle cette fonction pour refaire l'image.

- **LFComp v2 est presque à égalité avec AVIF 10 bits sur Kodak, mais ne le bat pas.** Ses fichiers sont
  1,4 % plus gros en moyenne (PSNR). Il gagne sur 10 images sur 24.
- La v2 bat JPEG, WebP, JPEG XL, HEVC et AVIF 8 bits en moyenne.
- La v2 fait des fichiers 17 % plus petits que la v1, à qualité égale (24 images sur 24).
- VVC n'est pas mesuré ici. Le son n'a pas de prototype.

## Taille de LFComp v2 à qualité égale (Kodak)

Moyenne sur 24 images, 4 qualités par image, environ 0,13 à 0,96 bit par pixel.
Un nombre négatif veut dire que LFComp est plus petit.

| Codec | PSNR | MS-SSIM | Images gagnées par LFComp (PSNR) |
|---|---|---|---|
| JPEG 4:2:0 | -61 % | -49 % | 24 / 24 |
| JPEG 4:2:0, tables réglées pour le PSNR | -53 % | -52 % | 24 / 24 |
| JPEG XL | -47 % | -32 % | 24 / 24 |
| WebP, réglé pour le PSNR | -36 % | -35 % | 24 / 24 |
| AVIF 4:2:0 8 bits | -12 % | -14 % | 23 / 24 |
| HEVC 4:4:4 10 bits | -9 % | -9 % | 21 / 24 |
| AVIF 4:4:4 8 bits | -7 % | -7 % | 21 / 24 |
| **AVIF 4:4:4 10 bits, le plus lent** | **+1,4 %** | **+1,1 %** | **10 / 24** |

Contre AVIF 10 bits, l'écart va de -12 % (image 17) à +15 % (image 08).
Sur 6 photos CLIC, jamais vues, la v2 est 4,3 % plus petite qu'AVIF 10 bits (5 photos gagnées sur 6).
Les deux résultats sont petits et changent beaucoup d'une image à l'autre.

## Conditions

- 1000 itérations par fichier : environ 117 s sur une RTX 4060 portable. Un jeu utilisait aussi la carte.
- Décodage : environ 4,4 s, démarrage de Python compris. AVIF est beaucoup plus rapide.
- Taille = octets du vrai fichier. L'image est décodée par un autre programme.
- Le décodeur contient 614 170 poids (1,14 Mo). Ils ne sont pas comptés dans la taille des fichiers.
- Ces réseaux sont appris sur 585 photos CLIC. Kodak n'a servi ni à l'apprentissage ni aux réglages.
  Les paires d'images les plus ressemblantes ont été regardées : ce sont des photos différentes.
- Le conteneur AVIF prend environ 280 octets. C'est un petit avantage pour LFComp sur les petits fichiers.
- JPEG XL ne vise pas le PSNR. La colonne MS-SSIM est plus juste pour lui.

## Ce qui a fait progresser la v2

- Un réseau commun environ 200 fois plus grand, livré avec le décodeur, appris sur 585 photos et non 12.
- Un réseau d'analyse qui donne un bon départ. Ensuite, les données sont réglées pour chaque image.
- Une meilleure simulation de l'arrondi : sans elle, l'apprentissage se dégradait après 10 000 pas.

## Limites

- Le décodage sur un autre PC n'est pas testé. Les données sont lues en calcul entier,
  mais la synthèse finale utilise des nombres flottants.
- Une seule taille de réseau est apprise. Les niveaux 2 à 5 du réseau d'analyse ne servent presque pas.
- `f(x, y)` décode toute l'image au chargement, puis lit la couleur au point demandé.
- Les fichiers de la v1 ne se lisent qu'avec le code de `archive_v1/`.

## Pistes pour passer devant AVIF 10 bits

1. Réparer le réseau d'analyse et continuer l'apprentissage. Le score baissait encore à la fin.
2. Essayer la quantification en treillis : environ -3 % en simulation seulement, sur la v1.
3. Intégrer le mélange de prédicteurs : -0,6 à -0,9 % en octets réels, sur la v1.
4. Essayer un réseau plus grand, et plus de 1000 itérations.

Ces gains ne sont pas prouvés sur la v2, et ils ne s'ajoutent pas forcément.

## Commandes

```powershell
.venv\Scripts\python -m lfcomp encode photo.png photo.lfc --lam 1e-3 --iters 1000
.venv\Scripts\python -m lfcomp decode photo.lfc photo_decodee.png
.venv\Scripts\python -m lfcomp at photo.lfc 100 200
.venv\Scripts\python bench\summary.py --ref avif444_10b
```

`--lam` règle la qualité : 3e-4 donne une belle image, 1e-2 donne un petit fichier.
Résultats bruts : `bench/results/`. Recherche : `recherche/NOTES.md`. Bilan de la v1 : `archive_v1/BILAN_v1.md`.
