# MedNeXt-v2 × BraTS — segmentation, compression et incertitude pour les gliomes

Projet de doctorat : segmenter les tumeurs cérébrales (gliomes) sur les IRM du défi **BraTS** avec
**MedNeXt-v2**, puis rendre le modèle plus léger (pruning structuré, quantification INT8) sans perdre en
précision, et mesurer la confiance de chaque prédiction (MC Dropout). Le projet comprend :

| Partie | Contenu |
|---|---|
| **Notebook Kaggle** | entraînement → évaluation → pruning → ré-affinage → quantification → incertitude → statistiques et figures |
| **Polycopié LaTeX** | cours complet (théorèmes, preuves) sur MedNeXt-v2 et tout le protocole |
| **Application web** | Gradio + visionneuse 3D NiiVue, déployable sur Hugging Face Spaces |

> ⚠️ Projet de recherche. Ni le modèle ni l'application ne sont des dispositifs médicaux.

---

## 1. Le modèle

MedNeXt-v2 est un U-Net 3D construit avec des blocs de type ConvNeXt. Chaque bloc enchaîne une convolution en
profondeur 3×3×3, une normalisation, une expansion 1×1×1 (×R), GELU, **GRN**, puis une compression 1×1×1, avec
une connexion résiduelle. La configuration utilisée est **L** :

| Réglage | Valeur |
|---|---|
| Entrée | 4 séquences IRM (T1, T1ce, T2, FLAIR), patchs 128³ |
| Sortie | 3 régions emboîtées WT ⊇ TC ⊇ ET (sigmoïdes) |
| Largeur de base n₀ | 32 (étages : 32, 64, 128, 256, 512 canaux) |
| Blocs par étage b / expansion R | (3, 4, 8, 8, 8, 8, 8, 4, 3) / (3, 4, 8, 8, 8, 8, 8, 4, 3) |
| Supervision profonde | oui (sorties aux résolutions 1/2 … 1/16) |
| **Paramètres** | **61 972 495** (31 354 575 après pruning à 50 %) |
| Coût par patch 128³ | 494,8 GMAC (257,5 GMAC après pruning) |

Ces nombres ont été vérifiés en exécutant le code du modèle.

**Poids pré-entraînés.** Les auteurs de MedNeXt-v2 ont annoncé la publication de leurs poids dans le dépôt
nnU-Net. Tant qu'ils ne sont pas disponibles, le notebook entraîne **depuis zéro** et l'écrit dans ses
résultats (`transfert_poids.json`). Dès qu'un checkpoint est fourni, il en déduit l'architecture et affiche le
pourcentage exact de paramètres transférés.

## 2. Le protocole (notebook)

| Étape | Ce qui est fait |
|---|---|
| Données | Découverte automatique des cas BraTS 2020/2021/2023 ; recadrage sur le cerveau ; z-score par séquence ; cache float16 |
| Découpage | 70 / 10 / 20 % (entraînement / validation / test), stratifié, figé dans `decoupage.json` |
| A — Entraînement | AdamW, échauffement + décroissance poly, précision mixte, augmentations 3D, perte BCE + Dice, SWA |
| B — Évaluation | Fenêtre glissante gaussienne + TTA miroir ; seuil de post-traitement ET choisi sur la **validation** |
| C — Pruning | Retrait de 50 % des canaux d'expansion de chaque bloc, avec compensation de moyenne dans le biais |
| D — Ré-affinage | Ré-entraînement court du modèle élagué, avec distillation depuis le modèle complet |
| E — Quantification | FP16, poids INT8 par canal (W8), activations INT8 simulées (W8A8) ; taille, MACs et latence |
| E bis — Incertitude | MC Dropout : entropie totale, aléatorique, information mutuelle ; AUROC, AURC ; seuil d'alerte réglé sur la validation |
| F — Statistiques | IC bootstrap à 95 %, Wilcoxon apparié + correction de Holm, Bland-Altman et Lin pour les volumes, calibration (ECE) |
| G / H — Sorties | 19 figures, export NIfTI des segmentations, `synthese.json` |

**Métriques** : conventions officielles BraTS 2023. Elles comprennent le Dice et le HD95 (374 mm si une seule des
deux segmentations est vide), la sensibilité et la spécificité, ainsi que les versions **lesion-wise**
(composantes 26-connexes, dilatation de 3, lésions ≤ 50 mm³ ignorées). Le TEST n'intervient dans aucun choix :
la meilleure époque, le seuil ET et le seuil d'alerte sont tous fixés sur la validation.

### Lancer sur Kaggle

1. Importez le notebook (voir la liste des notebooks plus bas), choisissez **GPU T4 ×2** et activez **Internet**.
2. *Add Input* : un jeu BraTS, par exemple `awsaf49/brats20-dataset-training-validation`, BraTS 2021 ou BraTS 2023-GLI.
3. *(Facultatif)* *Add Input* : le checkpoint MedNeXt-v2 pré-entraîné, ou renseignez `CONFIG["chemin_poids_preentraines"]`.
4. *Save Version → Save & Run All*.

Une session Kaggle dure au plus 12 h. Le notebook s'arrête proprement avant la limite (`budget_heures = 11`).
Chaque étape sauvegarde ses résultats et est sautée si elle a déjà été faite.

### Sauvegarde durable et reprise automatique

Dans `MedNextV2_Project_sauvegarde_durable.ipynb`, le notebook envoie **à chaque époque** une nouvelle version
d'un **Kaggle Dataset privé**. Cette version contient le dernier checkpoint (poids, optimiseur, échelonneur AMP,
SWA, historique), le meilleur modèle, le découpage, les résultats et les prédictions. À la réouverture, il
télécharge cette sauvegarde et reprend à l'époque suivante : il suffit de faire *Run All*.

À faire une fois :
1. Kaggle → *Settings → API → Generate New Token*.
2. Dans le notebook, *Add-ons → Secrets*, créez `KAGGLE_API_TOKEN` avec ce jeton et attachez-le au notebook.
3. Activez *Internet*.
4. Remplacez `VOTRE_PSEUDO` dans la cellule « 2 bis ».

Les checkpoints sont écrits de façon atomique : une coupure pendant l'écriture n'abîme jamais le précédent. Un
envoi qui échoue n'arrête pas l'entraînement ; il est retenté à l'époque suivante.

### Réglages utiles

| Variable d'environnement / clé | Effet |
|---|---|
| `MEDNEXT_PROFIL=leger` | patchs 96³ et moins d'itérations, pour tenir dans une session |
| `MODE_TEST_RAPIDE=1` | réseau minuscule et 2 époques : test de fumée en quelques minutes (résultats non interprétables) |
| `BRATS_RACINE`, `BRATS_CACHE`, `BRATS_SORTIE` | dossiers des données, du cache et des résultats |
| `MEDNEXT_POIDS` | chemin d'un checkpoint pré-entraîné |
| `BRATS_REPRISE` / `CONFIG["dossier_reprise"]` | reprise manuelle depuis la sortie d'une version précédente |

### Test de fumée en local (CPU)

```bash
MODE_TEST_RAPIDE=1 BRATS_RACINE=/chemin/vers/donnees BRATS_SORTIE=./resultats python3 mednext_brats_kaggle.py
```

Les tests intégrés vérifient les métriques (cas analytiques), les mesures d'incertitude, l'équivalence exacte
du pruning et l'aller-retour INT8.

## 3. L'application web (`app/`)

On envoie les 4 IRM d'un patient (`…_t1`, `…_t1ce`, `…_t2`, `…_flair`, `.nii` ou `.nii.gz`, co-recalées,
1 mm) et l'on obtient :
- la segmentation NCR / ED / ET, affichée en 2D et 3D dans **NiiVue** et téléchargeable en NIfTI dans l'espace
  d'origine du patient ;
- les volumes et ratios des sous-régions ;
- en option, une carte d'incertitude MC Dropout et une alerte « cas à revoir ».

**Même code, même nombre de paramètres que le notebook.** `construire_noyau.py` recopie à l'identique les
définitions du modèle et de l'inférence depuis `app/source/MedNextV2_Project.ipynb`. Par défaut, l'application
charge le modèle complet (61 972 495 paramètres). `preparer_poids.py` refuse de produire un paquet si le
nombre de paramètres diffère de celui du fichier du notebook. `verifier_equivalence.py` vérifie que
l'application redonne, voxel pour voxel, les prédictions du notebook.

```bash
python3 app/construire_noyau.py                        # après toute modification du notebook source
python3 app/preparer_poids.py /chemin/vers/resultats   # résultats du run Kaggle -> app/poids/mednext_brats.pt
python3 app/app.py                                     # http://127.0.0.1:7860
```

Mise en ligne sur Hugging Face Spaces (SDK Gradio) : `hf upload <utilisateur>/<space> app --repo-type=space`.
Voir [app/README.md](app/README.md) pour le détail : poids via Git LFS ou dépôt de modèle, matériel CPU ou GPU.

## 4. Le polycopié (`these/`)

[these/MedNeXt-v2_BraTS_polycopie.pdf](these/MedNeXt-v2_BraTS_polycopie.pdf) (97 pages) est un cours complet,
écrit en français, avec des définitions, environ 120 théorèmes et propositions, et des preuves détaillées.
Il couvre :
- les réseaux de neurones (du neurone formel à la rétropropagation) ;
- les convolutions et les normalisations ;
- l'architecture MedNeXt-v2, lue au niveau du neurone, avec l'entrée et la sortie de chaque bloc ;
- l'apprentissage, l'inférence, les métriques et les statistiques ;
- la compression et l'incertitude ;
- le protocole, plus des annexes de rappels et une correspondance cours ↔ code.

Les tableaux de résultats contiennent des emplacements `\acompleter`, à remplir avec les CSV du run.

```bash
cd these && latexmk -pdf main.tex
```

## 5. Organisation des fichiers

```
mednext-brats/
├── MedNextV2_Project_sauvegarde_durable.ipynb  ← notebook d'entraînement + sauvegarde durable (à utiliser sur Kaggle)
├── MedNextV2_Project_commente.ipynb            ← même protocole, noms en français et commentaires ligne par ligne
├── mednext_brats_kaggle.ipynb / .py            ← notebook généré depuis src/ (identique au précédent)
├── construire_notebook.py                      ← src/p*.py -> mednext_brats_kaggle.ipynb et .py
├── src/
│   ├── p1_config_donnees.py                    ← configuration, découverte des données, pré-traitement, découpage
│   ├── p2_modele_entrainement.py               ← augmentations, MedNeXt-v2, chargement des poids, pertes, entraînement
│   ├── p3_inference_metriques.py               ← fenêtre glissante, métriques BraTS, évaluation, incertitude
│   ├── p4_compression_stats_figures.py         ← pruning, quantification, statistiques, figures
│   └── p5_pipeline.py                          ← enchaînement des étapes A à H
├── src_avant_commentaires/                     ← src/ avant l'ajout des commentaires (référence)
├── outils/sauvegarde_durable/                  ← cellule de sauvegarde durable et script qui l'insère dans un notebook
├── app/                                        ← application web Gradio + NiiVue (voir §3)
└── these/                                      ← polycopié LaTeX (main.tex, sections/, figures/, scripts/figures.py)
```

**Quel notebook utiliser ?** `MedNextV2_Project_sauvegarde_durable.ipynb` pour entraîner sur Kaggle.
`MedNextV2_Project_commente.ipynb` pour lire et comprendre le code. Les deux ont le même comportement.
La version commentée (générée depuis `src/`) n'inclut pas encore la sauvegarde durable. Pour l'y ajouter :

```bash
python3 outils/sauvegarde_durable/patcher_notebook.py NOTEBOOK_ENTREE.ipynb NOTEBOOK_SORTIE.ipynb
```

## 6. Références principales

- S. Roy *et al.*, *MedNeXt-v2: Scaling 3D ConvNeXts for large-scale supervised representation learning in
  medical image segmentation*, arXiv:2512.17774, 2025.
- S. Roy *et al.*, *MedNeXt: Transformer-driven scaling of ConvNets for medical image segmentation*, MICCAI 2023.
- F. Isensee *et al.*, *nnU-Net*, Nature Methods 18:203–211, 2021.
- U. Baid *et al.*, *The RSNA-ASNR-MICCAI BraTS 2021 benchmark*, arXiv:2107.02314, 2021.
- Bibliographie complète : [these/sections/bibliographie.tex](these/sections/bibliographie.tex).
