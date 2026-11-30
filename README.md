# Sujet 17 · Détection des équipements de protection individuelle

Détection de **casques**, de **gilets** et de **personnes** sur des images de chantier avec **YOLOv8n**. Le modèle analyse les images en **416 × 416 sur CPU**. La sortie affiche les boîtes englobantes, les scores de confiance des équipements et un statut de conformité visuelle par personne.

[Notebook Google Colab](Sujet17_Colab.ipynb) · [Rapport d’expérimentation](RAPPORT.md) · [Modèle entraîné](model/best.pt) · [Résultats détaillés](resultats/test/construction-site-safety/metrics.json)

## Aperçu de l’exécution sur CPU

Ces trois images proviennent du jeu de test. Les annotations et les statuts ont été générés par le modèle livré.

| Conformité visuelle | Équipement à vérifier | Cas indéterminé |
| :---: | :---: | :---: |
| <img src="demo/sorties/conformite.jpg.annotated.jpg" width="285" alt="Scène de chantier annotée avec deux personnes conformes visuellement et une personne à vérifier"> | <img src="demo/galerie/a-verifier.jpg" width="285" alt="Personne annotée à vérifier avec casque et gilet non détectés"> | <img src="demo/galerie/indetermine.jpg" width="285" alt="Personne en bord de cadre et derrière un échafaudage avec un statut indéterminé"> |
| [Image en pleine taille](demo/sorties/conformite.jpg.annotated.jpg) | [Image en pleine taille](demo/galerie/a-verifier.jpg) | [Image en pleine taille](demo/galerie/indetermine.jpg) |

Les coordonnées des boîtes, les scores et les associations personne–équipement sont disponibles en JSON. [Prédictions de la galerie](demo/galerie/predictions.json) · [Prédictions de la démo Colab](demo/sorties/predictions.json)

## Lancer la démonstration

### Google Colab

1. Importe le [notebook Sujet17_Colab.ipynb](Sujet17_Colab.ipynb) dans [Google Colab](https://colab.research.google.com/).
2. Lance la **cellule 1**. Sélectionne `Sujet17_EPI.zip` quand Colab le demande, ou renseigne `DEPOT_GITHUB` avec l’URL du dépôt public contenant `epi/`, `demo/` et `model/` à sa racine.
3. Lance la **cellule 2** pour installer les dépendances, puis la **cellule 3** pour afficher les détections sur CPU.
4. Lance la **cellule 4** pour calculer et afficher les cartes de caractéristiques du modèle.

La **cellule 5** sert à reproduire l’apprentissage. Coche `REENTRAINER` puis exécute-la pour télécharger les jeux Kaggle, entraîner les deux phases et évaluer le checkpoint obtenu.

### Windows

Ouvre PowerShell à la racine du projet. Les commandes ci-dessous utilisent Python 3.12 en 64 bits et un environnement virtuel local.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m epi predict --source demo/images --output predictions
```

Pour analyser une image personnelle, remplace `demo/images` par le chemin du fichier dans `--source`. `--conf` règle le seuil de confiance, fixé à **0,25** par défaut. Les images annotées et leurs JSON sont écrits dans le dossier donné à `--output`.

## Données et entraînement

| Jeu public | Images dans l’archive | Entraînement | Validation | Test | Rôle |
| --- | ---: | ---: | ---: | ---: | --- |
| Hard Hat Detection | 5 000 | 192 | 96 | 96 | Adaptation à la détection des casques et des personnes |
| Construction Site Safety | 2 801 | 506 | 113 | 81 | Apprentissage des trois classes finales, dont le gilet |

- **Hard Hat Detection** fournit des annotations PASCAL VOC converties en coordonnées YOLO normalisées. Le sous-ensemble retenu utilise la graine 42 et préserve des exemples de la classe personne, peu représentée. [Jeu Kaggle](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection)
- **Construction Site Safety** fournit les annotations de gilet. Un exemplaire est conservé par nom source Roboflow et les fichiers identiques sont écartés. En cas de recoupement, le test est prioritaire sur la validation, puis l’entraînement. Les labels d’absence explicite sont conservés pour l’audit. [Jeu Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow) · [Dépôt de l’auteur](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)

| Phase | Initialisation | Apprentissage | Matériel |
| --- | --- | --- | --- |
| 1 · Hard Hat | YOLOv8n pré-entraîné sur COCO | 2 époques avec les dix couches du backbone gelées | CPU |
| 2 · Construction Site Safety | Meilleur checkpoint de la phase 1 | 12 époques, lots de 8, AdamW, backbone ajusté et tête à trois classes | NVIDIA GeForce GTX 960M |

La validation sélectionne le checkpoint selon le mAP50–95. Le test final est exécuté après cette sélection. Les [manifestes des données](resultats/donnees/) et les [journaux d’entraînement](resultats/entrainement/) permettent de vérifier les partitions, les pertes et les paramètres.

## Extraction de caractéristiques

L’image est redimensionnée en gardant ses proportions, complétée à **416 × 416**, convertie en RGB et normalisée entre 0 et 1. Des hooks PyTorch capturent les couches **4, 6 et 9** du backbone YOLOv8n. Leurs tenseurs ont respectivement les formes `1 × 64 × 52 × 52`, `1 × 128 × 26 × 26` et `1 × 256 × 13 × 13`. [Documentation YOLOv8](https://docs.ultralytics.com/models/yolov8/)

<p align="center">
  <img src="resultats/cartes/apres/cartes.png" width="850" alt="Cartes d’activation du backbone YOLOv8n aux couches 4, 6 et 9 après entraînement">
</p>

Chaque ligne de la planche montre l’image d’entrée et les quatre canaux de plus forte variance spatiale de la couche. [Visualisation avant fine-tuning](resultats/cartes/avant/cartes.png) · [Tenseurs après fine-tuning au format NPZ](resultats/cartes/apres/activations.npz)

## Résultats sur le jeu de test

Le modèle final a été évalué sur **81 images**. L’AP50 utilise un seuil d’intersection sur union (IoU) de 0,50. L’AP50–95 moyenne l’AP aux seuils de 0,50 à 0,95 par pas de 0,05. La moyenne entre les trois classes donne le mAP.

| Classe | Précision | Rappel | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Casque | 70,3 % | 52,2 % | 60,3 % | 28,4 % |
| Gilet | 32,0 % | 41,0 % | 40,9 % | 19,2 % |
| Personne | 46,7 % | 37,5 % | 32,3 % | 12,2 % |
| **Moyenne** | **49,7 %** | **43,5 %** | **44,5 %** | **19,9 %** |

| Courbe précision–rappel | Matrice de confusion normalisée |
| :---: | :---: |
| <img src="resultats/test/construction-site-safety/BoxPR_curve.png" width="410" alt="Courbes précision–rappel des trois classes sur le jeu de test"> | <img src="resultats/test/construction-site-safety/confusion_matrix_normalized.png" width="410" alt="Matrice de confusion normalisée sur le jeu de test"> |

Sur un **Intel Core i7-6700HQ**, avec quatre threads et le modèle déjà chargé, la prédiction prend **75,3 ms par image en médiane** et **90,2 ms au 95e percentile**. Le chronométrage comprend le prétraitement, la passe du modèle et la récupération des boîtes. [Métriques de détection](resultats/test/construction-site-safety/metrics.json) · [Mesures et audit par image](resultats/audit.json)

## Interpréter les statuts

| Statut | Signification |
| --- | --- |
| Conforme visuellement | Le modèle associe un casque près de la tête et un gilet sur le torse à la même personne. |
| À vérifier | Au moins un équipement attendu dans une zone observable n’a pas été détecté. |
| Indéterminé | Un cadrage incomplet, une boîte trop petite ou une association ambiguë empêche de conclure. |

L’audit a apparié **62 personnes sur 173** au seuil d’IoU de 0,50 et avec un seuil de confiance de 0,25. Le **rappel de 37,5 % pour la classe personne** limite la couverture de l’audit. Le statut « À vérifier » peut aussi résulter d’un équipement porté que le modèle a manqué. Sur certaines images, le modèle attribue une boîte « personne » à l’arrière-plan. [Exemple de faux positifs](demo/sorties/verification.jpg.annotated.jpg) · [Protocole et limites](RAPPORT.md)

## Reproduire l’entraînement

Avec l’environnement Windows installé, lance la commande depuis la racine du projet.

```powershell
.\.venv\Scripts\python.exe reproduire.py --work experiences/essai1 --device cpu --initial model/yolov8n-coco.pt
```

Le script récupère les archives Kaggle, convertit les annotations, entraîne les deux phases, évalue les checkpoints sur leurs jeux de test et exporte les cartes, l’audit et la démo. `--device 0` permet d’utiliser un GPU compatible avec PyTorch pour la phase finale. L’évaluation et l’inférence restent sur CPU.

Pour télécharger uniquement les données, lance `python -m epi download` depuis la racine. `--raw` permet de réutiliser un dossier d’archives déjà téléchargées. Le `.gitignore` exclut les données brutes dans `data/raw/` et les données préparées dans `data/yolo/`.

## Organisation du dépôt

| Emplacement | Contenu |
| --- | --- |
| [`Sujet17_Colab.ipynb`](Sujet17_Colab.ipynb) | Démonstration CPU, extraction de cartes et réentraînement facultatif |
| [`epi/`](epi/) | Import Kaggle, préparation, entraînement, test, inférence et audit |
| [`reproduire.py`](reproduire.py) | Exécution du pipeline de bout en bout |
| [`model/`](model/) | Poids officiels utilisés au départ et checkpoints entraînés |
| [`demo/`](demo/) | Images de test, annotations produites et sorties JSON |
| [`resultats/`](resultats/) | Manifestes, journaux, courbes, audit et cartes d’activation |
| [`requirements.txt`](requirements.txt) | Dépendances de l’installation locale |
| [`RAPPORT.md`](RAPPORT.md) | Protocole expérimental, métriques et limites |
