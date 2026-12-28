# LFComp v3 : moins de perte visible, et très haute qualité (recherche du 26 et 27/12/2026)

Étiquettes : **[LU]** = lu dans une source. **[MESURÉ]** = calculé ici, sur processeur, sans toucher au projet.
**[ESTIMÉ]** = mon avis, non vérifié. Un % négatif = fichiers plus petits (BD-rate). Aucune piste n'a été essayée dans LFComp.

## 1. Ce que j'ai mesuré

**A. Quatre mesures sur les fichiers v2.1 existants.** 6 images Kodak (01, 04, 07, 10, 13, 16), fixées d'avance
(8 prévues, 2 retirées faute de temps). 4 lambdas. AVIF 4:4:4 10 bits, vitesse 0, en-tête compris. Entre parenthèses : l'erreur type.

| LFComp v2.1 contre | PSNR | MS-SSIM | VMAF-neg | XPSNR (6Y+U+V)/8 |
|---|---|---|---|---|
| AVIF `tune=psnr` | -3,5 % (2,4) | +0,2 % (2,5) | -4,6 % (1,6) | -1,2 % (1,8) |
| AVIF `tune=iq` (réglé pour l'œil) | -19,1 % (2,6) | **+8,7 %** (5,3) | -11,6 % (3,1) | -11,9 % (3,0) |

- **Les mesures se contredisent.** Face à un AVIF réglé pour l'œil, LFComp perd en MS-SSIM et gagne avec les deux autres.
  On ne peut donc pas encore dire qui gagne pour l'œil. L'écart MS-SSIM va de +17 % (lambda 1e-2, 3 images) à +3 % (3e-4, 2 images).
- `tune=iq` est guidé par SSIMULACRA 2, que je n'ai pas pu calculer : programme absent d'ici.
- Limites : 6 images, erreurs types grandes, deux versions d'encodeur (`tune=psnr` : ffmpeg du projet, `tune=iq` : ffmpeg 9.1).
  Contrôle : mes fichiers `tune=psnr` retrouvent la référence du projet à 0,25 % près en PSNR.

**B. Plafond de la couleur.** Le format n'a pas de latent de chrominance en pleine résolution (`kc=1`). J'ai calculé la meilleure
chrominance possible par la partie linéaire seule. Son erreur limite le PSNR à **42,0 dB (image 24) - 53,7 dB (image 16)**,
45 à 51 dB le plus souvent. Le réseau de synthèse peut en deviner une partie. À 34 dB cela ne gêne pas ; à 45 dB, c'est presque un mur.

**C. Calcul sur le format.** L'arrondi final à 8 bits coûte environ 0,03 dB à 38 dB, 0,17 dB à 45 dB et 0,5 dB à 50 dB.

## 2. Quelle mesure suit l'œil ? [LU] Corrélation de rang avec l'avis humain (1 = parfait)

| Mesure | Haute fidélité, 6 codecs (1) | JPEG AI seul (1) | CID22, 22 000 avis (2) | Bas débit, codecs appris (3) |
|---|---|---|---|---|
| PSNR (Y en 1 et 2) | 0,816 | 0,815 | 0,625 | 0,298 |
| MS-SSIM | 0,941 | 0,918 | 0,755 | 0,601 |
| SSIMULACRA 2 | 0,913 | 0,841 | **0,882** | - |
| Butteraugli | 0,897 | 0,842 | 0,839 | - |
| VMAF-neg | 0,921 | **0,963** | (VMAF : 0,816) | - |
| CVVDP (ColorVideoVDP) | **0,961** | 0,843 | - | - |
| LPIPS / DISTS | - | - | 0,732 / - | 0,699 / 0,724 |
| Distance de Wasserstein (WD) | - | - | - | **0,90 à 0,91** |

(1) arxiv.org/html/2504.06301v2 : 300 images. (2) cloudinary.com/labs/cid22 : ce jeu a servi à régler SSIMULACRA 2 ; sur la partie
gardée à part, il obtient 0,885 (github.com/cloudinary/ssimulacra2). (3) arxiv.org/html/2412.00505 : 29 moyennes, 0,075 à 0,3 bpp.
- Aucune mesure n'est la meilleure partout. La plupart sont **trop optimistes** pour un codec appris (1). LFComp est concerné.

À ajouter au banc d'essai :

| Mesure | Programme | Licence | Taille |
|---|---|---|---|
| VMAF-neg, XPSNR | **Déjà sur ce PC** : ffmpeg du projet (`libvmaf`, modèle `vmaf_v0.6.1neg` ; `xpsnr`) | ffmpeg : selon le paquet | 0 |
| SSIMULACRA 2 | github.com/cloudinary/ssimulacra2 : code à compiler, pas de programme prêt | BSD-3 | non indiquée |
| SSIMULACRA 2, Butteraugli, CVVDP | codeberg.org/Line-fr/Vship : carte graphique, programmes prêts annoncés | MIT | non indiquée (dépôt : 5,1 Mio) |
| CVVDP | `pip install cvvdp` (github.com/gfxdisp/ColorVideoVDP), PyTorch, sert aussi de coût | MIT | non indiquée |
| DISTS / LPIPS | github.com/dingkeyan93/DISTS ; github.com/richzhang/PerceptualSimilarity | MIT / BSD-2 | VGG 58,9 Mo ; AlexNet 9,1 Mo |

- Conseil : juger avec SSIMULACRA 2, CVVDP et VMAF-neg, garder PSNR et MS-SSIM, et regarder des extraits à l'aveugle. Piège : une version de Vship (Vulkan) donne un SSIMULACRA 2 plus haut que l'original (dépôt, ticket 18). Contrôler d'abord 2 ou 3 images.
- VMAF-neg donne 97,4 et non 100 pour deux images identiques [MESURÉ] : il sature en très haute qualité.

## 3. Pistes pour l'œil

### Q1. MSE + MS-SSIM, d'abord dans l'encodeur seul
- Idée : D = MSE + β (1 - MS-SSIM). Même format, même décodeur.
- **[LU]** Cool-chic l'a fait pour CLIC 2024, avec β = 0,01 (arxiv.org/abs/2401.02156). Aucun gain isolé n'est publié. Un test humain sur
  9 coûts place DISTS et MS-SSIM en tête ; à 0,4 bpp MS-SSIM gagne sur 5 images sur 6, mais il donne une fois une peau de couleur
  fausse (ar5iv.labs.arxiv.org/html/2311.06084).
- **[ESTIMÉ]** Encodeur seul : -3 à -8 % en MS-SSIM, +2 à +5 % en PSNR. Avec le décodeur réappris : environ le double.
- Vitesse : décodage inchangé, encodage +10 à +20 % [ESTIMÉ]. Difficulté : faible (`Trainer.loss`, puis `loss_of`).
- **Plus petit essai** : 4 photos `t`, 3 lambdas, β = 0 ; 0,003 ; 0,01 ; 0,03. Multiplier D par une constante pour garder le même débit,
  car le décodeur attend un certain pas pour chaque lambda. Juger avec VMAF-neg et SSIMULACRA 2, **pas** avec MS-SSIM.

### Q2. MSE pondérée par la sensibilité de l'œil
- Idée : un poids par bloc, plus fort si le bloc est peu actif (forme WPSNR). L'erreur compte plus dans les zones lisses. La MSE garde les vraies couleurs.
- **[LU]** Pour la vidéo, la corrélation moyenne passe de 0,717 (PSNR) à 0,783 (WPSNR). L'auteur dit qu'en image fixe le résultat visuel égale ou
  dépasse un réglage fondé sur MS-SSIM (ITU Journal 3(1), 2020 : itu.int/dms_pub/itu-s/opb/journal/S-JOURNAL-ICTS.V3I1-2020-8-PDF-E.pdf).
- Limite vue dans le code : le pas est le même dans toute l'image. L'encodeur peut seulement mettre plus de zéros dans les textures. Une petite carte
  de pas (un nombre par bloc de 64) donnerait plus de liberté, mais change le format et demande un nouvel apprentissage.
- **[ESTIMÉ]** -2 à -5 % sur XPSNR. Vitesse inchangée. Difficulté : faible sans carte, moyenne avec. Essai : comme Q1, en plus.

### Q3. Distance de Wasserstein (WD), en option « belles textures »
- Idée : comparer des statistiques locales de VGG16. Les textures peuvent être refaites au lieu d'être copiées.
- **[LU]** C3 réglé par WD atteint un compromis proche de HiFiC avec moins de 1 % de ses calculs au décodage. À 0,075 - 0,3 bpp, il bat C3 réglé en MSE.
  Un exemple montre 15 % de bits en moins. Chaque pas d'encodage est **6 fois plus long** (arxiv.org/html/2412.00505), ou 2,3 fois dans
  Cool-chic 5 en vidéo (arxiv.org/abs/2611.07148). Ce dernier garde un terme MSE d'ancrage.
- **[LU] Pièges** : motifs répétés et petits détails déplacés (arxiv.org/html/2607.22783) ; petit texte illisible si la zone de comparaison est trop
  large (2412.00505) ; visages flous ou dédoublés à 0,15 bpp (arxiv.org/abs/2611.32220).
- **Contraire au but « le moins de perte possible »** : le détail inventé est une perte cachée. Rien trouvé sur son intérêt au-dessus de 0,5 bpp.
- **[ESTIMÉ]** Gain visuel réel sous 0,3 bpp, faible au-dessus. Encodage 2 à 6 fois plus lent. Poids VGG : 58,9 Mo, chez l'encodeur seulement.
- **Plus petit essai** : après Q1, 3 photos à 0,15 bpp, 0,2·MSE + WD à petite zone, avis à l'aveugle. Demande un téléchargement à autoriser.

### Q4. SSIMULACRA 2, Butteraugli, CVVDP ou VMAF-neg comme coût
- **[LU]** CVVDP est dérivable et fournit une fonction de coût ; ses auteurs conseillent de l'ajouter à L1 ou L2, ou de l'employer en fin de réglage.
  Régler un décodeur sur VMAF-neg seul fait tomber le PSNR de 31,6 à 13,9 dB, avec des damiers ; le mélange avec MSE et MS-SSIM évite cela
  (arxiv.org/html/2602.21336v1). Je n'ai trouvé aucune version PyTorch de SSIMULACRA 2.
- Avis : les garder comme **juges**. Un coût qui sert aussi de juge ne prouve rien.
### Q5. Mode PSNR ou mode œil, avec un seul décodeur
- **[LU]** Un seul décodeur, avec un réglage β en entrée, donne toute la gamme à partir du même fichier : environ 0,5 dB sous le meilleur codec en PSNR,
  et 1 à 1,5 dB de moins en mode réaliste (arxiv.org/abs/2212.13824).
- Trois niveaux pour LFComp : **(a)** `--mode oeil` change seulement le coût de l'encodeur, sans changer le format ; **(b)** une entrée « mode » comme celle de
  lambda, apprise avec les deux coûts, et 1 octet au plus dans le fichier ; **(c)** une deuxième synthèse, soit 305 000 poids et environ 0,6 Mo.
- **[ESTIMÉ]** (b) coûte 0 à 1 % en mode PSNR. Vitesse inchangée. Commencer par (a) ; faire (b) seulement si Q1 gagne. (c) est un repli.

## 4. Très haute qualité et sans perte

### Q6. Ouvrir la plage 40 à 50 dB
- **[LU]** Cheng, un codec appris profond, devient moins bon que des codecs plus simples à très haut débit : ses transformées complexes
  l'empêchent d'atteindre une très haute qualité (arxiv.org/html/2209.04847v2). Cool-chic est publié jusqu'à lambda = 1e-4 seulement (2605.20672, 2605.02726).
- À changer, dans cet ordre :
  1. **Lambda** : apprendre jusqu'à environ 3e-6 (`randint(-34, 18)` au lieu de -10). 45 dB demande sans doute 1,5e-5 à 5e-5 [ESTIMÉ].
     L'octet du fichier va déjà jusqu'à 1e-6 : le format suffit.
  2. **Chrominance au niveau 0** (`kc=0`), seulement sous un lambda choisi. Les latents passent de 2 à 4 par pixel :
     la lecture autorégressive serait environ 2 fois plus longue à haute qualité.
  3. **Précision** : l'apprentissage calcule la moyenne prévue en bfloat16 (8 bits utiles). Avec de grands latents, l'erreur devient visible.
     Mettre la sortie de l'entropie en float32.
  4. **Bornes** : 16 bits pour `amax`, échelle jusqu'à 2^10,8, entiers à 2^30. D'après la lecture du code, elles suffisent à 50 dB. À tester.
- **[ESTIMÉ]** Sans rien changer, le codec sort de sa plage et perd contre AVIF au-dessus de 42 dB. Après : égalité possible, pas certaine.
- **Plus petit essai** : sans apprentissage, 4 photos `t` avec lambda 1e-4, 3e-5 et 1e-5, contre AVIF et JPEG XL. Il faut aussi porter `BPP_MAX` de 2 à 6 dans `ref_codecs.py` : la référence s'arrête trop tôt.

### Q7. Sans perte, ou erreur bornée
- **[LU]** Bits par valeur, Kodak / CLIC : JPEG XL 2,865 / 2,737 ; FNLIC (surajusté, 12 331 s par image) 2,881 / 2,664 ; PerLIC-M (décodeur commun de
  48 000 poids, entiers, 0,1 s) 2,302 / 2,418 (arxiv.org/html/2611.37389). Le surajustement seul apporte donc peu sans perte.
  Avec une erreur de ±1 au plus : 1,81 sur Kodak (DLPR, 2209.04847).
- Pour LFComp : coder l'image vers 38-40 dB, puis le résidu avec un petit réseau entier. **Il faut d'abord une synthèse exacte au bit près** : aujourd'hui,
  5 à 10 valeurs changent selon le nombre de fils (NOTES.md). **[ESTIMÉ]** Au mieux proche de JPEG XL au premier essai. Difficulté : forte.

## 5. Comparer de façon juste
1. Donner à chaque codec son réglage pour l'œil **et** son réglage PSNR, et montrer les deux. AVIF : `tune=iq` (défaut de libavif depuis 1.4.0,
   aomedia.org) ; jusqu'à -12 % à SSIMULACRA 2 égal, référence non précisée (notes de libaom 3.12.0).
2. **Le ffmpeg du projet ne connaît que `psnr` et `ssim`.** `tune=iq` marche déjà sur ce PC en 4:4:4 10 bits avec ffmpeg 9.1 (WinGet) et `-usage allintra`
   [MESURÉ]. Le module `pillow_avif` contient libaom 3.14.1 (8 bits).
3. JPEG XL : effort 9, comme aujourd'hui. Il ne vise pas le PSNR : le juger sur les mesures de l'œil.
4. Ne pas conclure avec la mesure qui a servi de coût. Une moyenne sur 0,1 à 3 bpp peut inverser la conclusion : donner aussi l'écart par
   niveau de qualité (cloudinary.com/blog/contemplating-codec-comparisons), l'en-tête et les temps.

## 6. Classement
| Rang | Piste | Pourquoi |
|---|---|---|
| 1 | Banc d'essai : VMAF-neg, XPSNR et `tune=iq` (déjà là), puis SSIMULACRA 2 et CVVDP | Sans cela, on ne sait pas si on progresse pour l'œil |
| 2 | Q1, encodeur seul, avec Q5(a) | Petit code, format inchangé, attaque la faiblesse mesurée |
| 3 | Q6, essai sans apprentissage, puis lambda, puis chrominance | Répond à « le moins de perte possible » |
| 4 | Q2, MSE pondérée | Fidèle, sans détail inventé, mais effet limité par le pas unique |
| 5 | Q1 dans l'apprentissage, avec Q5(b) | Le vrai gain, mais des heures de carte. Seulement si 2 gagne |
| 6 | Q3, WD | Bas débit seulement, invente du détail |
| 7 | Q7, sans perte | Autre projet ; JPEG XL sans perte fait déjà ce travail |

## 7. Sources non ouvertes et doutes
- Refus ou échec : article FNLIC (openaccess.thecvf.com, erreur 403 ; chiffres pris dans PerLIC) ; « Perceptually optimised Cool-chic for CLIC 2025 »
  (openreview.net, contrôle anti-robot). Résultats de CLIC 2025 : non trouvés.
- 2607.22783 (JPEG AIC2026) : lu en HTML, mais son tableau de corrélations est illisible. Aucun chiffre repris.
- Plusieurs pages ont été lues par un outil de résumé, pas mot à mot : revérifier un chiffre avant de le publier.
- Un essai de réglage par image sur processeur a été abandonné (trop lent) : les gains de Q1 et Q2 restent des estimations.
