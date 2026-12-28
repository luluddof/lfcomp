# LFComp

**LFComp (« luluddof's function compression ») change une image en une petite fonction.**
Le fichier `.lfc` contient les données de cette fonction. Le décodeur l'appelle pour refaire l'image.

*English: LFComp is an experimental lossy image codec. Each image is overfitted into a small set of latents,
decoded by a shared 614k-parameter network. On Kodak it is 4.2 % smaller than 10-bit AVIF at equal PSNR
(1.9 % without the AVIF container), and about equal in MS-SSIM. It is much slower than AVIF. Docs are in French.*

> Projet de recherche. Le format peut changer : ne l'utilisez pas pour garder vos seules copies de photos.

## Résultats

Taille de LFComp v2.1 à qualité égale, sur les 24 images Kodak. Un nombre négatif veut dire que LFComp est plus petit.

| Codec | PSNR | MS-SSIM |
|---|---|---|
| JPEG 4:2:0 | -64 % | -50 % |
| JPEG XL (effort 9) | -50 % | -34 % |
| WebP, réglé pour le PSNR | -39 % | -36 % |
| HEVC 4:4:4 10 bits (x265) | -14 % | -10 % |
| AVIF 4:4:4 8 bits (libaom) | -12 % | -8 % |
| **AVIF 4:4:4 10 bits (libaom, réglage le plus lent)** | **-4,2 %** | **-0,4 %** |
| AVIF 10 bits, sans compter son en-tête de 289 octets | -1,9 % | +2,1 % |

**À savoir avant de comparer :**

- L'avance sur AVIF 10 bits est petite, et la moitié vient de l'en-tête AVIF. LFComp gagne sur 18 images sur 24,
  ou 14 sur 24 sans cet en-tête.
- AVIF est aussi réglé pour le PSNR dans ce tableau. Contre AVIF réglé pour l'œil (`tune=iq`, 6 images), LFComp est
  8,7 % plus gros en MS-SSIM, mais plus petit avec deux autres mesures. L'avis de l'œil n'est donc pas tranché.
- LFComp est réglé pour le PSNR. JPEG XL vise la qualité vue par l'œil : regardez plutôt la colonne MS-SSIM pour lui.
- **LFComp est lent** : environ 1 min 20 pour créer un fichier sur une RTX 4060 portable, sans compter les pauses si la
  carte chauffe. L'ouvrir prend environ 0,6 s avec le décodeur rapide (Windows, processeur avec AVX2), et 5 s sans lui.
- Le décodeur contient un réseau de 1,1 Mo, installé une fois. Il n'est pas compté dans la taille des fichiers.
- VVC et les codecs neuronaux récents ne sont pas mesurés ici.

Le détail, les conditions et les limites sont dans [BILAN.md](BILAN.md).

## Installation

Il faut Python 3.13 (seule version testée, sous Windows 11). Une carte NVIDIA est très conseillée pour créer des fichiers.

```
git clone https://github.com/luluddof/lfcomp
cd lfcomp
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Pour utiliser la carte graphique, installez d'abord la version CUDA de PyTorch : voir [pytorch.org](https://pytorch.org).

## Utilisation

```
.venv\Scripts\python -m lfcomp encode photo.png photo.lfc --lam 1e-3 --iters 1000
.venv\Scripts\python -m lfcomp decode photo.lfc photo_decodee.png
.venv\Scripts\python -m lfcomp at photo.lfc 100 200
```

- `--lam` règle la qualité : `3e-4` donne une belle image, `1e-2` donne un petit fichier.
- `encode --oeil` règle l'image pour l'œil. Sur 8 photos, les fichiers sont environ 10 % plus petits à MS-SSIM égal
  (la mesure qui sert au réglage), 4 % à VMAF-neg égal, et le PSNR ne change presque pas. Le format reste le même. L'image doit faire au moins 176 points de côté.
- `encode --lent` utilise l'ancien encodeur, environ deux fois plus lent. Il sert si le calcul rapide échoue.
- `at` appelle la fonction en un point (x, y) et donne sa couleur.
- `decode --python` force le décodeur d'origine. Il est plus lent et n'est pas protégé contre les fichiers piégés.

En Python, le fichier devient une vraie fonction :

```python
from lfcomp import fonction
f = fonction.load("photo.lfc")
f(100, 200)      # couleur RGB au point x = 100, y = 200
```

## Fonctionnement

1. L'image est décrite par 7 grilles de nombres entiers, de la plus fine à la plus grossière.
2. Un réseau commun, livré avec le décodeur, change ces grilles en image.
3. L'encodeur règle les grilles, et parfois de petites corrections du réseau, pour **cette** image.
4. Un second réseau et un mélange de prédicteurs écrivent les grilles avec très peu d'octets.

L'idée vient des codecs « surajustés », comme COOL-CHIC et C3. LFComp y ajoute un grand décodeur commun.

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| `lfcomp/` | le codec, l'apprentissage et les réseaux appris (`priors/`) |
| `lfcomp/natif/` | le décodeur rapide en Rust : code source et DLL pour Windows |
| `bench/` | les programmes de mesure et les résultats bruts |
| `tests/` | les tests : `python -m pytest tests` |
| `recherche/` | les essais et les notes, avec ce qui n'a pas marché |
| `archive_v1/`, `archive_v2/` | les anciennes versions |

Les photos ne sont pas dans le dépôt, car elles appartiennent à leurs auteurs. Les réseaux sont appris sur
[CLIC 2020](https://data.vision.ee.ethz.ch/cvl/clic/) et le test utilise [Kodak](https://r0k.us/graphics/kodak/).
Kodak n'a servi ni à l'apprentissage ni aux réglages.

## Licence

[MIT](LICENSE), luluddof. Projet réalisé avec l'aide de Claude (Anthropic).
