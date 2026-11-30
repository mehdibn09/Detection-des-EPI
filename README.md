# Sujet 17 · Détection d’équipements de protection individuelle

Projet de vision artificielle sur images fixes. Le modèle **YOLOv8n** localise trois classes, **casque**, **gilet** et **personne**, puis associe les équipements aux personnes détectées. L’inférence du modèle final utilise le CPU et une entrée carrée de **416 × 416 pixels**.

## Démonstration sur Windows

Dans un terminal PowerShell ouvert dans ce dossier, avec Python 3.11 ou 3.12 en 64 bits.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m epi predict --source demo/images --output predictions
```

Pour analyser sa propre image, passer son chemin à `--source`. Le dossier de sortie contient une image annotée par entrée et un JSON avec les boîtes `xyxy` en pixels, les scores de confiance, les associations, les statuts et les temps de prédiction. Le seuil de confiance par défaut est 0,25 et peut être réglé avec `--conf`.

## Jeux publics et méthode

| Phase | Jeu | Classes de détection | Fonction |
|---|---|---|---|
| 1 | Kaggle Hard Hat Detection | Casque, personne | Adaptation au domaine du chantier à partir de YOLOv8n COCO |
| 2 | Kaggle Construction Site Safety | Casque, gilet, personne | Fine-tuning de la tête finale et transfert des deux classes déjà apprises |

- **Hard Hat Detection** fournit 5 000 paires image–XML. Le pipeline transforme les boîtes PASCAL VOC en coordonnées YOLO normalisées, retire les doublons binaires et construit trois partitions avec la graine 42. L’expérience locale prélève un sous-ensemble déterministe et conserve davantage d’images annotées `person`, une classe rare. Les annotations `head` servent uniquement à distinguer les catégories de la source lors de la conversion. [Fiche Kaggle](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection)
- **Construction Site Safety** fournit les annotations nécessaires pour le gilet. Le pipeline préserve l’attribution officielle train/validation/test, conserve un exemplaire par nom source Roboflow et écarte les fichiers identiques. En cas de recoupement, le test est prioritaire sur la validation, elle-même prioritaire sur l’entraînement. Seules les annotations des trois classes finales alimentent la tête YOLO. Les labels explicites `NO-Hardhat` et `NO-Safety Vest` sont préservés pour l’audit. [Fiche Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow) · [Dépôt de l’auteur](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection)

L’entrée du réseau est obtenue par redimensionnement avec conservation des proportions, remplissage et normalisation RGB. Les cartes du backbone sont capturées par hooks PyTorch aux couches 4, 6 et 9. Les données brutes des activations sont exportées en NPZ avec un aperçu PNG. Les journaux et poids des deux expériences tracent les étapes d’entraînement supervisé. [Architecture et modes YOLOv8](https://docs.ultralytics.com/models/yolov8/)

## Lecture de la conformité

| Statut | Règle utilisée |
|---|---|
| Conforme visuellement | Un casque et un gilet sont associés à la personne. |
| À vérifier | Au moins un équipement attendu dans une zone observable n’a pas été détecté. |
| Indéterminé | Les équipements manquants sont dans des zones tronquées, trop petites ou ambiguës. |

Le casque est recherché près de la tête et le gilet dans la région du torse. Chaque équipement est associé au plus à une personne. Un résultat sans personne détectée est signalé séparément. Une occlusion, une mauvaise localisation ou un objet porté à la main peuvent affecter le résultat. Une personne « à vérifier » peut porter un équipement que le modèle a manqué.

## Reproduire le projet

```powershell
.\.venv\Scripts\python.exe reproduire.py --work experiences/essai1 --device cpu
```

Cette commande télécharge les jeux publics Kaggle et les poids officiels, prépare les données, entraîne les deux modèles, évalue les deux checkpoints sur leurs jeux de test respectifs, exécute l’audit de conformité, extrait les cartes de caractéristiques et génère une démonstration CPU. Si les archives sont déjà présentes, `--raw` pointe vers leur dossier. Un GPU PyTorch compatible peut être utilisé pour l’entraînement avec `--device 0`. L’évaluation et la démo restent sur CPU. Voir `reproduire.py --help` pour ajuster le budget d’entraînement.

Les deux archives originales sont disponibles dans `data/raw` dans le dossier de travail local. La commande `python -m epi download` les récupère après extraction du ZIP de remise. L’option `--initial model/yolov8n-coco.pt` réutilise les poids officiels joints au projet.

| Emplacement | Contenu |
|---|---|
| `epi/data.py` | Import Kaggle, validation des classes, conversion, dédoublonnage et manifestes |
| `epi/model.py` | Fine-tuning, métriques de détection et hooks PyTorch |
| `epi/recognition.py` | Inférence CPU, attribution des EPI par personne, dessin et audit |
| `model/` | Checkpoints entraînés, dont `best.pt` pour les trois classes finales |
| `resultats/` | Inventaires, manifestes, journaux d’apprentissage, métriques et cartes |
| `demo/` | Exemples d’images de test et résultats annotés |
| `RAPPORT.md` | Protocole exécuté, résultats chiffrés et limites observées |
