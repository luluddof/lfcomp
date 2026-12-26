# Recherche experimentale : coder les memes latents avec moins d'octets

Donnees : kodim19, 03, 08 (lambda 0.001, 3000 iterations, sans a priori). Latents fixes, donc PSNR identique.
Reglages choisis sur **kodim19**. Validation sur **03 et 08**. Les % sont des % du FICHIER TOTAL (negatif = plus petit).

## Resultats
| Methode (0 bit envoye) | 19 | 03 | 08 | Preuve |
|---|---|---|---|---|
| Melange d'experts + SSE | -0,74 | -0,90 | -0,63 | octets reels, decodage exact |
| Reseau en ligne puis melange + SSE | -0,80 | -0,99 | -1,09 | octets reels ; mu et echelle du reseau fournis au decodeur |
| Melange, depart appris sur les 2 autres images | -0,91 | -1,05 | -0,73 | debit ideal |
| Reseau en ligne seul | -0,44 | -0,63 | -0,77 | debit ideal |
| Gaussienne generalisee par grille (2 o/grille) | -0,05 | -0,08 | -0,05 | debit ideal, parametres comptes |
| Gaussienne generalisee par grille et par echelle | -0,31 | -0,48 | -0,25 | idem |

## Ce qui ne marche pas
- Corriger en ligne l'echelle, le biais ou la derniere couche de l'ARM : 0 % au mieux (kodim19), souvent pire.
- Livrer un second reseau appris sur 2 autres images : +2,4 a +4,8 % sans adaptation (+9,4 % avec une seule image).
- Envoyer moins de bits pour les poids de l'ARM : -1 bit sur W1 et W2 gagne ~165 o mais perd plus sur les latents,
  meme avec le melange (19 : -0,75 devient +0,11 ; 03 : -0,92 devient +0,29).

## Quantification (theorie et simulation, source de Laplace sans memoire)
- Marge maximale (Blahut-Arimoto) : 8,8 % du fichier (19), 8,3 % (03).
- Vrai treillis a 4 etats simule : 3,2 % (19), 3,1 % (03). ESTIMATION, pas mesuree dans LFComp.
- 53 % des octets de kodim19 viennent de latents d'echelle < 0,3 : le treillis y gagne peu par symbole.

## Verifications
- `verif.py` : on change les symboles futurs, on recalcule l'ARM, les entrees et le reseau : les predictions passees ne bougent pas.
- `final.py` : codage puis decodage arithmetique, symboles identiques, taille reelle a 3 octets de l'ideal.
- `resultats.txt` montre des tailles « reel » trop grandes : le premier codeur arithmetique tronquait l'intervalle. Corrige depuis.

## Limites
- 3 images, un seul lambda. Les temps sont approximatifs (PC partage).
- Calculs en flottants : pour un format portable, il faut des tables entieres (exp, log, melange), comme dans `entropy.py`.

## Version 2 (25 et 26/12/2026) : grands réseaux communs

- Décodeur livré : 614 170 poids (1,14 Mo). Il est appris sur 585 photos CLIC train. Aucune image Kodak.
- Un seul jeu de réseaux pour toutes les qualités : lambda est une entrée des réseaux.
- Le contexte d'entropie est calculé en entiers exacts, rangés dans des float64 (sommes sous 2^53).
- La synthèse reçoit aussi la loi prévue de chaque latent (mu et échelle), sans coût dans le fichier.
- Apprentissage : `train_prior` (m2, 22 000 pas), puis `train_prior --relax` (m3, 6 500 pas), puis `refine_prior` (m4).
- Erreur trouvée 1 : avec « bruit pour le débit, arrondi pour l'image », l'analyse finit par exploiter l'écart
  entre les deux (évaluation 2,33 à 10 000 pas, puis 2,62 à 22 000). `--relax` corrige cela (2,28).
- Erreur trouvée 2 : le calcul en bfloat16 de la partie linéaire coûtait 0,3 dB au décodage. Il est en float32.
- Reste à faire : les niveaux 2 à 5 du réseau d'analyse sont presque inactifs ; une seule taille de réseau essayée.

## Version 2.1 (26/12/2026) : même taille de réseaux, mieux appris, et mélange adaptatif

lnJ = ln(1e4·(MSE + λ·bpp)). À λ = 1e-3, -0,01 de lnJ vaut environ -1,6 % de débit. Réglages sur t00-t07 seulement.

### Pourquoi les niveaux 2 à 5 de l'analyse étaient inactifs
- Cause : pas de normalisation. Les activations explosent (jusqu'à 1e8 au niveau 6), puis les `hardswish` restent
  bloqués à 0. L'entrée des couches `out.2` à `out.6` est nulle à 100 % (`recherche/v21/morts.py`).
- Enjeu pour les octets : aucun. Après 1000 itérations, lnJ depuis l'analyse / la pyramide simple / des latents déjà réglés :
  t00 1,8282 / 1,8301 / 1,8249 ; t03 1,7495 / 1,7495 / 1,7505 ; t05 1,4197 / 1,4206 / 1,4225. Non réparé.

### Apprentissage du décodeur (`lfcomp/refine_stream.py`, juge `recherche/v21/juge2.py`, 300 it., latents seuls)
| Essai, départ m4 (= v2) | lnJ contre v2 |
|---|---|
| Adam, 4 700 pas | -0,0107 |
| SOAP, 4 000 pas (temps GPU proche) | -0,0134, avance non nette (une photo) |
| Décodeur élargi à 1,10 M poids, 3 000 pas | -0,0049 |
| Départ SOAP, puis Adam 80 min (15 800 pas), fin en arrondi dur | -0,0367 |
| Puis Adam 40 min de plus (8 070 pas) = **réseaux livrés d2** | -0,0381 |
- Les photos d'apprentissage changent tout le temps : chaque lot est réglé 80 ou 90 visites, puis remplacé.
- Le gain plafonne avec cette recette. L'effet propre de l'arrondi dur n'est pas mesuré.
- Piège : les lnJ affichés pendant l'apprentissage ne se comparent pas entre essais (λ et photos au hasard).

### Encodeur
- RDO des symboles (déplacer un symbole de 1 vers sa prévision, avec contrôle du vrai coût) : -0,0003 sur t05 et t00. Retiré
  (`recherche/v21/rdo_essai.txt`). L'arrondi doux fait déjà ce travail.
- Écarts de poids par image : gain de 0,007 à λ <= 1e-3, neutre à 3e-3, perte de 0,003 à 0,006 à 1e-2. Coupés pour λ >= 5e-3.

### Format
- Octet 0xC7 : mélange adaptatif (`lfcomp/mixing.py`, tables livrées `priors/mix1.npz`). L'encodeur garde le plus petit des
  deux formats. Les fichiers 0xC6 (v2, réseaux 1) restent lisibles.
- Les entiers du contexte sont bornés à 2^30. Avec des latents au hasard, les réseaux 2 montaient à 1e11.
- La synthèse est en flottants : 5 à 10 valeurs sur 1,2 million changent de ±1 selon le nombre de fils.

### Validation (vrais fichiers, 1000 itérations, 4 λ, BD-rate ; négatif = plus petit)
4 photos sur les 6 prévues : arrêt décidé pour le temps de calcul. v18 et v19 ne sont pas utilisées.

| | v14 | v15 | v16 | v17 | Moyenne |
|---|---|---|---|---|---|
| PSNR, v2 contre AVIF 10 bits | -16,1 | -28,7 | -9,9 | -2,3 | -14,2 % |
| PSNR, v2.1 contre AVIF 10 bits | -21,1 | -32,8 | -14,8 | -4,7 | -18,4 % |
| PSNR, v2.1 contre v2 | -6,1 | -6,1 | -5,6 | -2,4 | **-5,0 %** |
| dont sans le mélange | -5,5 | -5,1 | -4,5 | -1,6 | -4,2 % |
| MS-SSIM, v2 contre AVIF 10 bits | -16,5 | -25,9 | -5,3 | -2,2 | -12,5 % |
| MS-SSIM, v2.1 contre AVIF 10 bits | -18,2 | -28,0 | -2,7 | -0,6 | -12,4 % |
| MS-SSIM, v2.1 contre v2 | -2,2 | -2,9 | +2,1 | +1,6 | **-0,3 %** |

- Ces photos étaient déjà faciles pour la v2 : ne pas généraliser l'écart avec AVIF. Kodak est le vrai test.
- Le gain en MS-SSIM est nul. À λ égal, la v2.1 dépense moins d'octets, avec un PSNR proche mais un MS-SSIM plus bas.
  Cause probable, non prouvée : l'apprentissage et le réglage ne minimisent que l'erreur quadratique, donc les textures
  peu utiles au PSNR sont simplifiées. Piste : ajouter un terme MS-SSIM au coût, à l'encodage et à l'apprentissage.

### Kodak (24 images, 96 fichiers, 1000 itérations)
- Contre AVIF 10 bits : PSNR -4,21 % (erreur type 1,2 ; 18/24), MS-SSIM -0,41 % (16/24).
- Le conteneur AVIF prend 289 octets (ftyp 32, meta 249, début de mdat 8). Sans lui : PSNR -1,9 % (14/24), MS-SSIM +2,1 % (10/24).
- Contre la v2 : PSNR -5,51 % (24/24), MS-SSIM -1,57 % (16/24). Le mélange adaptatif compte pour -0,99 %.
