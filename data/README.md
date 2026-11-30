# Données du Sujet 17

L’entraînement utilise **Hard Hat Detection** pour apprendre à détecter les casques et les personnes, puis **Construction Site Safety** pour entraîner le modèle final sur les trois classes, dont le gilet. [Hard Hat Detection sur Kaggle](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) · [Construction Site Safety sur Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)

Après installation des dépendances, lance ces commandes depuis la racine du projet pour télécharger les archives et préparer les partitions YOLO.

```text
python -m epi download
python -m epi prepare --source hard-hat-detection --train-limit 192 --holdout-limit 96
python -m epi prepare --source construction-site-safety
```

Les archives sont enregistrées dans `data/raw/` et les partitions préparées dans `data/yolo/`. La cellule 5 du notebook effectue ces opérations automatiquement lors du réentraînement. La démonstration de la cellule 3 utilise les poids et les images d’exemple fournis dans le projet. [Notebook Colab](../Sujet17_Colab.ipynb) · [Manifestes et inventaires](../resultats/donnees/)
