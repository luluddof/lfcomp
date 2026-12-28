# Décodage plus rapide de LFComp — rapport final (27/12/2026)

Le décodeur natif (Rust) lit les fichiers .lfc actuels. Le format ne change pas.
Rien n'est modifié hors de ce dossier. Pas de commit. La seule partie qui change le format est l'essai du chapitre 6.

## 1. Exactitude (construction finale)
| Contrôle | Résultat |
|---|---|
| 62 fichiers x 10 décodages (1, 2, 4, 6 fils, calcul de secours forcé, 2 DLL) | latents, mu, échelles : 0 écart |
| hardswish entier, les 65 536 entrées, 2 DLL | 0 écart avec la formule float64 d'origine |
| Images de 1001x751 et 1801x1201, codées sans réglage | 0 écart ; même image à 1, 3 et 6 fils |
| Programme seul : 64 fichiers | même image que la DLL ; code 5 pour les réseaux d1 |

- Les 62 fichiers : 8 Kodak v2.1, 4 vrais fichiers v2 (0xC6, d1), `tests/data/v2.lfc`, et 49 petites images :
  1x1, 1x9, 9x1, 7x5, 2x2, 3x200, 200x3, 33x65, 65x33, 127x129, 64x64, d1 et d2, avec et sans mélange ; bruit ; lambda 1e-6 à 1.
- Image contre torch (6 fils) : 0 à 18 valeurs changent par fichier, toujours de 1 (au plus 18 sur 1 179 648).

## 2. Image fixe : OUI, déjà le cas, sans coût en plus
- torch change avec le nombre de fils : 1 à 9 valeurs sur 1 179 648, à 2 ou 4 fils par rapport à 1 fil (3 fichiers).
- Le natif donne la même image : 280 décodages de 56 fichiers, gros et petits cœurs, 1 à 6 fils, 2 DLL,
  et modes flottants du programme appelant changés exprès. 0 image différente.
- Pourquoi : chaque pixel suit un ordre d'opérations fixe. Opérations : FMA, +, x, min, max, arrondi. IEEE 754 fixe leur résultat.
  Pas d'exp ni de fonction système (l'exponentielle de lambda est dans une table livrée). Le mode flottant est imposé au départ.
- Vérification indépendante : `fixe.py` contient une référence numpy **sans FMA matérielle**. 30 fichiers, 253 062 valeurs : 0 écart.
- Donc : prouvé sur ce PC, probable sur tout PC avec AVX2 et FMA (pas d'autre PC essayé). La référence sert aussi de définition pour un portage.
- Choix pour l'utilisateur : prendre la synthèse native comme définition officielle. Elle diffère de torch de ±1 sur très peu de valeurs.

## 3. Fichiers abîmés ou hostiles
- 37 100 cas courts avec la DLL (31 100 avec pages de garde) et 1 200 avec le programme seul. **0 arrêt anormal, 0 accès hors tampon vu.**
  Cas : fichier tronqué, octets changés, en-tête faux, tailles jusqu'à 65 535, corps au hasard ou constant, drapeaux de poids au hasard.
- Pages de garde : une page interdite touche la fin (ou le début) de chaque tampon. L'outil a été testé : il voit un seul octet dehors.
- Cas le plus lent : 5,7 s avec pages de garde (33x32767, 128 octets) ; 0,9 s avec la DLL normale.
- Protections ajoutées :
  - mémoire estimée avant toute réservation, limite `lim` (4 Gio par défaut) ; moins de fils si cela suffit, sinon code 4 ;
  - nombre total de pas borné (64 par latent + 256 par octet) ; les fichiers du corpus n'en prennent que 12 % au plus ;
  - latent plus grand que `amax` refusé ; fin de flux contrôlée (état 2^31, tous les mots lus). L'original ne contrôle pas ces points.
- Codes : 0 bon ; 1 abîmé ; 2 image rendue mais fin de flux fausse ; 3 hors des bornes prouvées ; 4 mémoire ; 5 réseaux inconnus.
- Reste : si Windows manque de mémoire pour une petite zone de taille fixe, le programme s'arrête (non essayé).
- **Attention** : le décodeur d'origine n'a aucune de ces protections. Ne pas lui passer sans contrôle un fichier d'Internet refusé (code 3).
- Mémoire : environ 2,0 Go au plus pour 3000x2000 à 6 fils ; voir `lfc_memoire`. Avec 4 Gio, 5000x3300 passe avec un seul fil ; 6000x4000 est refusé (5,7 Go) : il faut alors monter `lim`.

## 4. Temps, original et natif alternés (ms, médiane [min - max], 9 essais, 6 fils, PC partagé)
| Fichier | Original | DLL 6 fils | DLL 1 fil | Programme seul (6 fils) | Rapport |
|---|---|---|---|---|---|
| kodim05 3e-4 | 2225 [1844-2569] | 447 [330-543] | 1057 [928-1424] | 471 [385-634] | 4,9 |
| kodim05 1e-3 | 2114 [1759-2390] | 389 [302-464] | 984 [827-1184] | 411 [306-496] | 5,6 |
| kodim13 3e-4 | 2371 [1824-2841] | 468 [335-489] | 1097 [954-1307] | 602 [475-5424] | 5,1 |
| kodim19 1e-3 | 1896 [1598-2311] | 341 [268-409] | 895 [814-979] | 411 [339-831] | 6,0 |
| kodim08 3e-3 | 1901 [1691-2595] | 332 [293-446] | 929 [820-1159] | 389 [329-3564] | 5,4 |
| kodim20 1e-2 | 1841 [1583-2133] | 329 [273-364] | 887 [752-1009] | 373 [327-3992] | 5,8 |

- **Correction** : le gain est de 5 à 6 fois. Le « 7 à 10 » du premier rapport était trop flatteur, comme je le craignais.
- « Programme seul » compte le démarrage, la lecture et l'écriture d'un PPM.
- Python lancé à froid, kodim05 1e-3 : 5413 [5072-14394] contre 621 [538-1063], soit environ 9 fois (torch n'est plus chargé).
- PC plus calme (autre série, 9 essais, kodim05 1e-3) : 229 ms à 6 fils.

## 5. Ce qui bloque, ce qui est prouvé
- Front d'onde impossible avec le format actuel : état rANS unique, et mélange modifié après chaque bit.
  Le contexte et la synthèse se font donc par bandes sur les autres fils, pendant le décodage en série.
- Prouvé pour tout fichier : les sommes du contexte d'origine restent sous 2^49,8 (poids livrés, |x| <= 3·2^30), donc exactes en float64.
- int32 seul déborde (2^31,1 mesuré). Le natif groupe les sommes sous 2^31 avec des bornes calculées pendant le décodage, puis passe en int64.
  Hors de ces bornes il rend le code 3 ; jamais vu sur un fichier valide.
- Compilateur : rustc 1.99.1 et rust-lld, déjà présents. gcc est en 32 bits ; ni MSVC ni SDK Windows.

## 6. Vrai format à 2 flux (essai fini, `deux/`, magique 0xC8) : PAS utile maintenant
- Niveaux 1 et 0, lignes paires et impaires dans deux flux. Vrais fichiers écrits et relus : 10 fichiers, 50 décodages identiques.
- Taille : +0,11 % en moyenne (de -0,04 à +0,38 %).
- Vitesse : x1,09 à 6 fils (médiane de 10 fichiers, de 1,01 à 1,23) et **x0,94 à 4 fils** (plus lent).
- Explication probable : à 4 fils, le travail total (contexte et synthèse compris) occupe déjà tous les fils.
  Il faut d'abord alléger ce travail. Mon estimation d'avant (partie en série divisée par 1,9) ne se voit pas sur le temps total.
- Pas d'essai de fichiers abîmés pour ce format.

## 7. Recherche web (résumés de recherche, pages non lues)
- [Overfitted image coding at reduced complexity](https://arxiv.org/html/2403.11651v1) : décodeur C, ARM d'environ 50 ms au plus sur Kodak (EPYC 7282).
- [Cool-chic 5.0](https://arxiv.org/pdf/2605.02726), [LANCE](https://arxiv.org/pdf/2605.20672) : pas de temps absolu trouvé.

## 8. Intégrer
1. Copier `natif/dec.rs`, `noyaux.rs`, `sys.rs`, `dll.rs`, `exe.rs`, `construit.sh`, puis `natif.py` et `exporte.py`
   (dans ces deux-là, changer les chemins et retirer `outil`).
2. Livrer `lfc_avx2.dll`, `lfc_vnni.dll`, `poids1.bin`, `poids2.bin` ; `lfcdec.exe` si voulu (d2 seulement, AVX2).
   `poids*.bin` est à refaire avec `exporte.py` à chaque changement de d1, d2 ou mix1.
3. `codec.decode` : demander `natif.choix()` ; None -> décodeur d'origine. Codes 1, 2, 4 -> erreur claire. Code 3 -> original, seulement si la source est sûre.
4. Tests à garder : `compare.py`, `abime.py`, `fixe.py`, `verif_exe.py`.
- À savoir : en priorité basse, Windows a laissé le décodeur attendre sans fin. Le mode économie semble en cause :
  depuis que `outil.py` le coupe, cela n'est plus arrivé, même après une construction. L'antivirus, soupçonné au premier rapport, n'est donc
  sans doute pas la cause. La DLL n'est pas signée.

## 9. Refaire les contrôles (depuis ce dossier, `..\..\.venv\Scripts\python`)
`sh natif/construit.sh` ; `corpus.py` (petits fichiers) ; `base.py 3` (références Kodak) ; `compare.py` ; `fixe.py` ;
`abime.py garde_fin 1 3000` ; `grande.py 1001 751 code` ; `temps.py 9` ; `verif_exe.py` ; `sh deux/construit.sh` puis `deux_flux.py`.
Les références sont dans le dossier temporaire `TMP` de `outil.py`.

## Pas fait
Autre PC, ARM, processeur sans AVX2 ; image de plus de 2 Mpx contre l'original ; oneDNN ou numba pour le contexte ; allègement de la synthèse.
