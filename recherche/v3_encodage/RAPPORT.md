# Encodage plus rapide : rapport final (28/12/2026)

lnJ = ln(1e4·(MSE + λ·bpp)), plus bas = mieux. À λ 1e-3, -0,01 vaut environ -1,6 % de débit.
Codes de λ : 0 = 1e-3 ; 6 = 2,8e-3 ; 13 = 9,5e-3 (noté « 0,01 »). Photos t00 à t07 seulement, ni Kodak ni v18-v23.
Les temps excluent les pauses contre la chaleur. D'autres programmes chargeaient le PC pendant presque toutes les mesures.

## Résumé
- **Commande `encode` complète : environ 2 fois plus rapide** (156 s contre 77 s en moyenne), sans perte de qualité visible.
- Écriture du fichier : octets identiques à l'ancienne écriture pour les mêmes latents.
- Un meilleur réseau d'analyse ne permet PAS de passer à 300 itérations sans perte.
- À bas débit, le réglage n'est pas la cause du retard sur AVIF.

## 1. Commande complète, ancien contre nouveau (`duel.py`, λ 1e-3, 1000 itérations, ordre alterné)

| Photo, tour | Ancien | Nouveau | Gain | Octets | lnJ réel, nouveau - ancien |
|---|---|---|---|---|---|
| t00, 1 | 148,1 s | 71,3 s | 2,1 | 17 491 / 17 519 | +0,0003 |
| t05, 1 | 174,8 s | 87,7 s | 2,0 | 8 135 / 8 091 | -0,0042 |
| t00, 2 | 165,4 s | 78,7 s | 2,1 | 17 527 / 17 479 | +0,0018 |
| t05, 2 | 134,1 s | 70,3 s | 1,9 | 8 133 / 8 151 | -0,0017 |
| Moyenne | 155,6 s | 77,0 s | **2,0** | | -0,0009 |

lnJ réel : vrais octets et image décodée en 8 bits.

### Pourquoi le gain a varié de 1,7 à 3,6 selon les essais
Mesure par blocs de 60 itérations sur t00 (`temps.py`, 2 ou 3 répétitions ; « ordinaire » = autres programmes en marche, 60 à 90 %) :

| Processeur | λ | Ancien, ms par itération | Nouveau | Gain |
|---|---|---|---|---|
| ordinaire | 1e-3 | 133 (95 à 205) | 75 (66 à 93) | 1,8 |
| ordinaire | 0,01 | 140 (123 à 149) | 58 (58 à 59) | 2,4 |
| occupé à 100 % (12 processus d'essai) | 1e-3 | 190 | 94 | 2,0 |
| occupé à 100 % | 0,01 | 185 | 62 | 3,0 |

- Cause principale : la charge du processeur. L'ancien calcul attend Python à chaque opération, donc il ralentit quand d'autres
  programmes tournent. Le nouveau en dépend beaucoup moins. Le « 3,6 » de la première étude vient d'un PC très chargé.
- L'attente `cuda.synchronize` ne change rien de net (128 et 134 ms contre 133 et 140). Les pauses de la garde ont un effet
  faible et irrégulier. L'horloge de la carte (2,0 à 2,5 GHz) n'explique pas l'écart.
- Chiffre à retenir : **environ 2 fois** pour la commande complète. Dans `ecart.log` (λ 0,01), c'est 1,7 fois (98 s contre 58 s).

## 2. L'écart de +0,0021 vu au début : du hasard (`ecart.py`, λ 0,01, 1000 itérations)

| lnJ, rapide - original | graine 0 | graine 1 | graine 2 |
|---|---|---|---|
| t00 | -0,0017 | -0,0034 | +0,0012 |
| t05 | +0,0001 | +0,0023 | +0,0008 |

Moyenne -0,0001, erreur type 0,0009 : pas de perte visible. Une perte sous 0,002 reste possible, elle n'est pas exclue.
Contrôles : bruit neuf à chaque pas rejoué (corrélation 0,006) ; mêmes pas, températures et états d'Adam sur 1000 itérations
avec un coût simple (`verif_boucle.py`). L'original refait deux fois avec le même bruit diverge autant que le graphe (`verif.log`).
Deux vrais défauts de la première version, à λ < 5e-3, ont été corrigés : en phase finale, Adam repartait de zéro et le meilleur
tour n'était pas gardé. Les lignes « rapide » à 1e-3 de `essai3.json` datent d'avant cette correction.

## 3. Écriture du fichier
- quantize incrémental : plans, poids et J identiques bit à bit, 6 cas sur 6 (t00, t03, t05 ; λ 1e-3 et 2,8e-3 ; 7 à 15 groupes).
  Temps en fin d'essai : environ 3,3 s contre 0,9 s.
- Fichiers identiques octet par octet, 6 cas sur 6 (t00, t03, t05 ; λ 1e-3 et 0,01). Encodage hors réglage :
  5,1 à 6,3 s contre 1,7 à 2,5 s à λ 1e-3 ; 1,8 à 2,3 s contre 1,0 à 1,1 s à λ 0,01.
- Version livrée dans `lfcomp/`, photos entières (`livre.py`) : octets identiques, 4 cas sur 4. Temps : t00 λ 1e-3 : 9,14 s contre 3,50 s ; t05 λ 1e-3 : 7,48 s contre 3,70 s ; t00 λ 0,01 : 2,72 s contre 2,15 s ; t05 λ 0,01 : 2,73 s contre 2,30 s.
- Le contexte entier reste calculé sur le processeur dans la version livrée, avec le même code que le décodeur. Sur la carte,
  rien ne garantit que cuDNN garde des entiers exacts en float64.

## 4. Question principale : lnJ selon les itérations et le départ (`courbe.py`)
Écart moyen avec 1000 itérations depuis l'analyse actuelle, sur t00, t03, t05, une graine. Entre parenthèses : les trois photos.

| Départ | Itérations | λ 1e-3 | λ 0,01 | Temps de réglage |
|---|---|---|---|---|
| analyse actuelle | 100 | +0,039 (0,060 0,029 0,028) | +0,047 (0,052 0,037 0,050) | 6 s |
| analyse actuelle | 200 | +0,019 | +0,019 | 10 s |
| analyse actuelle | 300 | +0,010 (0,019 0,008 0,003) | +0,011 (0,013 0,007 0,013) | 16 s |
| analyse actuelle | 500 | +0,005 | +0,004 | 24 s |
| pyramide simple | 300 | +0,011 | +0,011 | 15 s |
| latents déjà réglés | 100 | +0,026 | +0,039 | 5 s |
| latents déjà réglés | 300 | +0,005 | +0,009 | 15 s |
| latents déjà réglés, réglage doux | 300 | +0,005 | +0,008 | 15 s |
| latents déjà réglés | 500 | +0,001 | +0,003 | 25 s |

- Conclusion : même un départ parfait laisse +0,005 à +0,009 à 300 itérations. Un réseau d'analyse réel ferait moins bien.
  Il ferait gagner peu d'itérations. L'analyse et la pyramide se valent à 300 itérations.
- À temps égal : à 100-200 ms par pas, l'ancien calcul fait environ 500 pas pendant que le nouveau en fait 1000. Le gain est
  alors d'environ 0,004 (lu sur la courbe, pas mesuré à part).
- Choix utile : 500 itérations coûtent environ +0,004 pour deux fois moins de temps de réglage.

## 5. Bas débit, photos texturées (`bas_debit.py`, λ 0,01, une graine)

| | t04 : lnJ, bpp, PSNR | t06 | t07 |
|---|---|---|---|
| (a) actuel, 1000 | 3,6397 ; 0,2087 ; 27,39 | 3,7712 ; 0,2500 ; 27,07 | 3,2696 ; 0,0433 ; 26,54 |
| (b) λ 0,003 puis croissant, 1000 | 3,6448 ; 0,2155 ; 27,50 | 3,7764 ; 0,2568 ; 27,16 | 3,2748 ; 0,0470 ; 26,58 |
| (b2) 500 à λ 0,003 puis 500 à 0,01 | 3,6430 ; 0,2117 ; 27,43 | 3,7725 ; 0,2533 ; 27,12 | 3,2691 ; 0,0434 ; 26,54 |
| (c) actuel, 4000 | 3,6388 ; 0,2057 ; 27,33 | 3,7689 ; 0,2460 ; 27,00 | 3,2717 ; 0,0429 ; 26,52 |

(b) est pire de 0,005 partout. (c) change de -0,0023 à +0,0021. L'hypothèse du mauvais minimum est rejetée sur ces photos.
La cause est donc plutôt le décodeur ou le format ; cet essai ne dit pas lequel.

## 6. Intégration dans `lfcomp/`
- Nouveau `rapide.py` (graphe CUDA, quantize incrémental, lois en parallèle). `codec.py` l'utilise par défaut. Le format,
  `codec.encode` et les 1000 itérations ne changent pas. Ancien calcul : `rapide=False`, ou `--lent` en ligne de commande.
- Repli automatique, avec un avertissement : sans CUDA, sous 20 itérations, ou si la mémoire manque avant ou pendant la capture.
- **Limite** : si CUDA invalide la capture elle-même, torch 2.7 ne s'en remet pas dans ce processus. L'encodeur s'arrête alors
  avec un message qui demande `--lent`. Ce cas n'arrive qu'avec une faute provoquée dans les tests.
- **À faire, hors de ma zone** : `bench/run_lfcomp.py` et `recherche/v21/outil.py` posent leur garde de chaleur sur `Trainer.loss`.
  Le réglage rapide n'appelle plus cette fonction, donc cette garde ne protège plus. Remplacer par `codec.Trainer.pause = Guard()`.
- La commande `encode` n'a pas de garde, comme avant, mais elle charge maintenant la carte davantage.
- `tests/test_encodage.py` : 25 tests réussis. Les 18 anciens tests réussissent aussi.
- Chaleur pendant l'étude : pointes à 86-90 °C malgré la pause au-dessus de 82 °C, car la carte monte de 10 °C en quelques secondes.
  Les blocs de `temps.py` (4 à 12 s) tournaient sans garde à l'intérieur : c'est là que les 90 °C ont été atteints.

## 7. Recherche web (lue par résumé automatique, non vérifiée)
- Cool-chic 5.0 (arXiv 2605.02726) : SOAP pour les réseaux, Adam pour les latents ; sans SOAP, +2,8 % de débit.
- HyperCool (arXiv 2509.18748) : départ prédit, environ 40 % d'itérations en moins, mais moins bon résultat final. Cohérent avec la partie 4.

## 8. Pas fait
Réglages d'optimiseur (`reglages.py`, prêt, jamais lancé) et arrêt automatique par image.
À λ 1e-3, la qualité repose sur les 4 paires de la partie 1, pas sur un essai à 3 graines.
