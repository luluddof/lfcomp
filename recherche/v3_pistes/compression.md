# LFComp v3 : pistes pour réduire la taille à qualité égale (recherche du 26/12/2026)

Trois étiquettes : **[LU]** = lu dans une publication. **[MESURÉ]** = calculé ici sur nos fichiers existants, sans carte
graphique. **[ESTIMÉ]** = mon avis, non vérifié. Un % négatif = fichiers plus petits (BD-rate, PSNR).
Les gains estimés ne s'additionnent pas. Aucune piste n'a été essayée dans LFComp.
## 1. Où LFComp perd aujourd'hui
- **[MESURÉ] Kodak, contre AVIF 10 bits sans ses 289 octets d'en-tête, à PSNR égal** (interpolation simple entre les CRF) :

| lambda | 0,0003 | 0,001 | 0,003 | 0,01 |
|---|---|---|---|---|
| Écart moyen | -2,6 % | -1,9 % | -0,5 % | +3,7 % |
| Écart médian | -2,5 % | -1,8 % | -1,4 % | 0,0 % |
| Pire image | 08 : +5,7 % | 12 : +7,3 % | 12 : +12,0 % | 02 : +31,5 % |

- La perte est concentrée sur le **bas débit** et sur peu d'images : 01, 02, 06, 08, 12, 16. À 0,01, les images 01 et 02 perdent
  27 % et 31 %. En octets réels avec l'en-tête : 21 % et 15 %.
- **[MESURÉ, `v21_diagnostic/i.log`, v2, photos CLIC]** L'écart avec AVIF suit le débit (corrélation de rang +0,66) et l'activité
  (+0,55). Il ne suit **pas** l'anisotropie (-0,14 à -0,18). L'idée « AVIF gagne sur les textures allongées » n'est donc
  pas prouvée par nos mesures. « AVIF gagne sur les textures denses, surtout à bas débit » est plus sûr.
- **[MESURÉ]** Notre décodeur coûte environ **67 000 multiplications par pixel** : contexte 22 000, autorégressif 10 000,
  synthèse 35 000. Compté d'après la forme des poids.

## 2. Repères publiés [LU]

| Codec | Multiplications/pixel | Kodak contre VVC | Source |
|---|---|---|---|
| Cool-chic 5.0.1 (réseau par image, payé dans le fichier) | 2 000 | -3,9 % (VTM 28.3) | orange-opensource.github.io/Cool-Chic/results/image.html |
| TinyLIC Small (décodeur commun, sans réglage par image) | 20 000 | +5,4 % (VTM 22) | arxiv.org/html/2610.22421 |
| TinyLIC Base (idem, 10,6 M poids codeur compris) | 51 000 | -0,8 % (VTM 22) | idem |
| MLICv2, puis avec 3000 pas de réglage des latents | très lourd | -16,5 %, puis -20,5 % (VTM 17) | arxiv.org/html/2504.19119v3 |

- Les versions de VTM diffèrent : comparer avec prudence. La position de LFComp face à VVC **n'est pas mesurée**.
- **[ESTIMÉ]** TinyLIC Base est moins coûteux que nous et égale VVC sans régler les latents. Le réglage des latents apporte
  souvent 4 à 10 % (MLICv2 : 3,9 points ; décodeurs peu profonds : 9,9 points, ar5iv.labs.arxiv.org/html/2304.06244).
  Il reste donc sans doute de la marge **à coût égal** : notre structure ou notre apprentissage n'est pas optimal.

## 3. Pistes

### A. Réapprendre avec beaucoup plus d'extraits différents, et SOAP jusqu'au bout
- **[LU]** SOAP au lieu d'Adam, après convergence, Kodak : ELIC -3,5 %, TCM -2,9 %, LALIC -2,4 %, DCAE -2,3 % ; Adam prolongé
  de 300 à 1000 époques ne change que 0,02 % (arxiv.org/html/2601.20769v1). Dans Cool-chic 5.0, retirer SOAP coûte +2,8 %
  sur CLIC20 (arxiv.org/html/2605.02726v2). TinyLIC et MLICv2 utilisent environ 100 000 images. LFComp : 585.
- **[MESURÉ dans le code et les notes]** La dernière étape (23 870 pas, lots de 2, 80 à 90 visites) n'a vu qu'environ **560 extraits
  différents** de 448 x 448 (les étapes d'avant en ont vu bien plus). Notre essai SOAP court : -0,0134 contre -0,0107 de lnJ pour Adam, soit 0,4 %, avance non nette.
  Les 40 dernières minutes n'ont donné que 0,0014.
- Aucune étude contrôlée trouvée sur l'effet du nombre d'images. **[ESTIMÉ]** -0,5 à -2 %. Vitesse de décodage : inchangée. Difficulté : faible. Coût : heures de carte graphique.
- **Plus petit essai** : partir de d2, même durée, trois bras : 85 visites (témoin), 40 visites (deux fois plus d'extraits), SOAP.
  Juger avec `juge2.py`. Si plus d'extraits ne change rien, la diversité ne compte pas : arrêter. Sinon, il faudra peut-être
  plus de photos, donc un téléchargement à autoriser.

### B. Latents vectoriels à 1/8 et 1/16, et grands noyaux aux niveaux grossiers
- Idée : ajouter 8 à 32 canaux par bloc. Chaque canal devient un motif appris, souvent orienté, comme une base de transformée.
  Mettre les calculs à 1/4 et 1/8 (peu chers), pas en pleine résolution (16 canaux aujourd'hui).
- **[LU]** Décodeur à deux couches et grand noyau contre une seule couche : +15,8 points contre BPG pour seulement 4 000 opérations
  de plus par pixel (2304.06244). Noyaux de 5 à 7 : -2,5 % sur Kodak, puis gains décroissants jusqu'à 11 (LLIC,
  arxiv.org/abs/2304.09571). MIRC met 4 canaux aux niveaux grossiers ; -10,5 % contre VTM 22, mais sur CLIC2020, et le gain des
  canaux seuls n'est pas isolé (arxiv.org/html/2609.04274v1).
- **Aucun** chiffre trouvé pour des filtres allongés (bandes 1 x n) dans un codec appris.
- **[MESURÉ, `d.log`]** Sans prédiction directionnelle, les fichiers AVIF grossissent de 0,4 à 21 % selon la photo (6 photos,
  à PSNR égal). **[MESURÉ, `g.log`]** Coder après coup le résidu de luminance en DCT ne gagne rien. Il faut donc un
  apprentissage conjoint, pas une couche ajoutée à la fin.
- **[ESTIMÉ]** -2 à -6 %. C'est le plus grand potentiel et le plus grand risque : notre décodeur élargi ne gagnait presque rien après un
  apprentissage court. Vitesse : neutre si on retire des calculs en pleine résolution. Difficulté : forte (format, analyse, contexte).
- **Plus petit essai** : ajouter à d2 une grille 1/8 de 16 canaux, avec une branche de synthèse initialisée à zéro. 3 000 pas, contre un
  témoin sans la grille et de même durée. Continuer si lnJ baisse de plus de 0,01 (1,6 %). Un petit gain ne prouve pas l'échec.

### C. Plusieurs décodeurs spécialisés en concurrence, choisis par bloc
- Idée : livrer 2 à 8 jeux de poids (ou de modulations). Le fichier dit lequel sert dans chaque bloc. Les poids livrés sont gratuits.
- **[LU]** Avec M = 2, 4, 8 codecs, blocs de 128 : -4,1, -5,6, -7,4 % sur Kodak ; -8,6, -11,8, -14,5 % sur CLIC. Carte des modes : moins de
  1 % du fichier. Conditions : très petits réseaux (1 433 opérations/pixel) et latents **non réglés** par image
  (arxiv.org/pdf/2605.13243). Dans un gros modèle d'entropie, 4 experts ne donnent que -1,7 % (arxiv.org/pdf/2608.10947).
- **[ESTIMÉ]** -1 à -3 % : nos réseaux sont 47 fois plus lourds, donc moins à gagner. Décodage : presque inchangé. Encodage : plus long si on
  essaie chaque mode. Difficulté : moyenne. Un seul jeu par image est bien plus simple que par bloc (raccords, contexte).
- **Plus petit essai** : classer les extraits en 2 groupes (textures denses, reste). Affiner d2 sur chaque groupe pendant 30 min, plus un
  témoin sur tout. Sur t00-t07, garder le meilleur jeu par image. Continuer si le gain dépasse 1 % face au témoin.

### D. Corriger le bas débit sur les textures denses
- **[ESTIMÉ]** Hypothèse : à 0,01, le réglage part de latents presque nuls et reste dans un mauvais minimum. Aucune publication lue ne le prouve.
  Autre cause possible : le décodeur est trop faible pour ces textures.
- **[ESTIMÉ]** 0 à -1,5 % en moyenne, plus sur les images 01, 02, 16. Décodage inchangé. Difficulté : faible.
- **Plus petit essai (le moins cher de tous)** : sans apprentissage, à lambda 0,01, sur des photos CLIC texturées (pas Kodak). Comparer le départ
  actuel, un départ réglé à 0,003 puis lambda croissant, et 4 000 itérations. Si rien ne bouge, la cause est le décodeur (pistes A, B, C).

### E. Quantification en treillis (dépendante)
- **[LU]** VVC, tout intra, contre RDOQ : -3,5 % (VTM 1.0, cité par arxiv.org/pdf/2008.11420). Codec appris, 4 états, décodeur réappris, **sans**
  autorégressif : -1,9 à -2,0 % sur Kodak (arxiv.org/html/2506.08662v1). Avec un contexte autorégressif PixelCNN++, réseau faible :
  +0,2 à +0,5 dB sous 0,16 bpp ; les auteurs voient le gain baisser quand le modèle grandit (arxiv.org/pdf/2001.09417).
- **[LU] Réseaux de points (cousins du treillis)** : le gain fond avec un bon contexte : -8,3, -2,3, puis -0,95 % avec un contexte
  autorégressif spatial, du plus petit au plus grand codec (arxiv.org/html/2411.16119v1).
- Aucun article trouvé sur un treillis dans un codec **surajusté**. Compatible en principe : le décodeur connaît l'état. Mais à
  l'encodage, chaque chemin a son propre passé, donc son propre contexte autorégressif.
- **[ESTIMÉ]** -0,5 à -1,5 %, sous les 3 % simulés sur la v1. Décodage : coût presque nul. Encodage : plus long. Difficulté : forte, et il faut
  réapprendre le décodeur. Notre RDO symbole par symbole nul n'élimine pas cette piste : le treillis change les points de reconstruction.
- **Plus petit essai** : latents réels de 4 photos, mu et échelle figés, treillis à 4 états contre arrondi. Cible : latents non arrondis avant la fin.
  Puis recalculer le vrai contexte. Arrêter si le gain sur D + lambda R passe sous 1 % après ce recalcul.

### F. Un prédicteur par moindres carrés en plus dans le mélange
- Idée : au décodage, chercher des voisinages semblables déjà lus, puis prédire par moindres carrés. Zéro bit, image identique.
- **[LU]** LC3EM, Kodak : -0,65 % pour ce prédicteur seul sur Cool-chic 4.0 ; -2,9 % avec fusion apprise et réglage ; seulement -1,1 % sur
  Cool-chic 5.0. Plus fort sur les images d'écran : -7,7 % sur un jeu (arxiv.org/html/2609.29192v1).
- **[ESTIMÉ]** -0,2 à -0,6 %, car notre mélange existe déjà. Décodage : nettement plus lent (un petit système par latent), et calcul entier exact
  à écrire. Difficulté : moyenne.
- **Plus petit essai** : hors ligne, sur les latents en cache de `v21_entropie`, processeur seul. Ajouter l'expert et compter les bits idéaux.
  Arrêter sous 0,3 %.

### G. Dictionnaire de motifs livré, lu par attention
- **[LU]** Ajouter 128 entrées : de -4,2 à -7,3 % contre VTM 12.1, Kodak, petit modèle d'essai (arxiv.org/html/2504.00496v2). Mais un autre travail
  n'obtient presque rien sans un apprentissage spécial : -15,84 à -15,97 %, puis -17,33 % avec (arxiv.org/pdf/2611.07644).
- **[ESTIMÉ]** -0,3 à -1,5 %. Difficulté : forte, car l'attention doit être en entiers exacts. Décodage : un peu plus lent.
- **Plus petit essai** : dictionnaire dans `ent.*` seulement, en flottant, synthèse et latents figés, 3 000 pas. Arrêter si les bits baissent de moins de 1 %.

### H. Petits essais presque gratuits
- **Orientation de l'image** (8 choix, 3 bits). **[LU, résumé seul]** Un système complet (plusieurs réseaux, choix par bloc, orientations)
  annonce -21 % sur Kodak, sans détail par outil (DOI 10.1109/TCSVT.2020.3000331). **[ESTIMÉ]** -0,1 à -0,4 %. Essai : 4 orientations, 300 itérations.
- **Température de départ 0,35** au lieu de 0,25 (valeur de Cool-chic 5.0 ; le reste de notre réglage est déjà le même). **[ESTIMÉ]** 0 à -0,3 %.
- **Chrominance en pleine résolution, en option.** **[MESURÉ, `g.log`]** v12 à 0,0003 : -2,3 % ; presque 0 sur les cinq autres photos. **[ESTIMÉ]** 0 à -0,2 %.

## 4. À écarter ou à mettre en dernier
- **Gaussienne généralisée, mélanges de lois.** [LU] Loi généralisée par élément : -1,7 à -2,9 % contre une gaussienne ; mélange de gaussiennes : pire que
  la gaussienne dans 6 codecs sur 7 (arxiv.org/html/2411.19320v2). Mais nos mesures v1 donnent -0,05 à -0,5 %, et le mélange adaptatif couvre déjà cela.
- **Contexte entre niveaux** (IFCE : +3,8 % si on le retire de Cool-chic 5.0). LFComp transmet déjà un contexte de tous les niveaux grossiers.
- **Carte d'information en plus pour l'entropie.** [LU] LANCE -1,4 % sur Kodak contre Cool-chic 4.0 (arxiv.org/html/2605.20672v1) ; hyperlatents -0,5 %.
  Nos niveaux grossiers jouent déjà ce rôle. [ESTIMÉ] moins de 0,3 %.
- **Contexte causal plus large** : [MESURÉ, `h.log`, v2] une correction à 8 cases, apprise par image, est pire : +0,0 à +1,5 %. Un contexte
  large appris d'avance n'est pas testé.
- **Plus de poids réglés par image.** [LU] Photos naturelles : -9,79 % avec adaptateurs contre -9,82 % en réglant seulement les latents
  (adaptateurs de Tsubota, arxiv.org/abs/2211.00918). Utile surtout pour dessins et images d'écran.

## 5. Limites et sources
- Beaucoup de pages ont été lues par un outil qui résume. Les chiffres clés de Cool-chic 5.0, MoEE, LLIC, TCQ 2020 et de la concurrence spatiale ont
  été relus dans le texte des PDF. Les autres sont à revérifier avant de les citer.
- Pas ouverts : C3 (2312.02753, fichier trop gros), la page `compression_performance.html` de Cool-chic (404), l'article TCSVT 2020 (résumé seul),
  le texte de MoRIC (aucun chiffre obtenu). TinyLIC et LIC-Audit : lus en partie.
- Une première recherche donnait -2,4 % pour Cool-chic 5.0 sur Kodak ; la page, lue deux fois, donne -3,9 % pour la 5.0.1.
- Aucune comparaison AVIF contre VTM en 4:4:4 sur Kodak trouvée. Mesurer VTM sur nos images serait le repère le plus utile.

## 6. Classement (gain possible, risque et coût ensemble)
| Rang | Piste | Gain estimé | Décodage | Difficulté |
|---|---|---|---|---|
| 1 | D. Bas débit : autre départ, lambda croissant | 0 à -1,5 % | inchangé | faible |
| 2 | A. Plus d'extraits différents, SOAP | -0,5 à -2 % | inchangé | faible |
| 3 | C. Décodeurs spécialisés | -1 à -3 % | presque inchangé | moyenne |
| 4 | B. Latents vectoriels et grands noyaux | -2 à -6 % | neutre si bien réparti | forte |
| 5 | E. Treillis | -0,5 à -1,5 % | presque inchangé | forte |
| 6 | F. Moindres carrés dans le mélange | -0,2 à -0,6 % | nettement plus lent | moyenne |
| 7 | G. Dictionnaire | -0,3 à -1,5 % | un peu plus lent | forte |
| 8 | H. Orientation, température, chrominance | 0 à -0,5 % | inchangé | faible |
