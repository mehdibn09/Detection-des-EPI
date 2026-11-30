# Sujet 17 · Rapport d’expérimentation

## Objectif

Détecter le casque, le gilet et la personne sur une image de chantier. Le prototype affiche les boîtes et indique, par personne, si le port des deux équipements est visible ou si le cas exige une vérification.

## 1. Import et préparation

Les archives ont été téléchargées directement depuis l’API publique de Kaggle. Hard Hat Detection contient **5 000** paires image–XML et fournit les annotations de casque et de personne. Construction Site Safety ajoute les annotations de gilet. Les classes et les décomptes de chaque partition sont enregistrés dans [les inventaires et manifestes](resultats/donnees/). [Hard Hat Detection](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) · [Construction Site Safety](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)

| Jeu | Entraînement | Validation | Test |
|---|---:|---:|---:|
| Hard Hat Detection | 192 | 96 | 96 |
| Construction Site Safety | 506 | 113 | 81 |

Les coordonnées PASCAL VOC ont été normalisées au format YOLO. La phase 1 utilise un sous-ensemble déterministe qui préserve des exemples de la classe rare `personne`. La phase 2 retire les doublons binaires et les variantes partageant le même nom source Roboflow, soit 700 images retenues sur 2 801. Les trois partitions de chaque jeu ont des groupes et empreintes SHA-256 disjoints. Un contrôle d’empreinte visuelle n’a signalé aucun candidat de quasi-doublon entre le train Hard Hat et les partitions CSS de validation et de test au seuil de 3 bits.

## 2. Extraction de caractéristiques

YOLOv8n utilise un backbone convolutionnel dont les sorties des couches 4, 6 et 9 ont été capturées par PyTorch. L’image est redimensionnée et complétée à **416 × 416**, convertie en RGB et normalisée entre 0 et 1. Pour une image, les trois cartes ont respectivement les dimensions `1 × 64 × 52 × 52`, `1 × 128 × 26 × 26` et `1 × 256 × 13 × 13` dans l’ordre lot, canaux, hauteur, largeur. Chaque grille montre les quatre canaux de plus forte variance spatiale parmi toutes les activations exportées dans le NPZ. [YOLOv8](https://docs.ultralytics.com/models/yolov8/)

- [Activations du modèle pré-entraîné](resultats/cartes/avant/cartes.png)
- [Activations du modèle après fine-tuning](resultats/cartes/apres/cartes.png)

## 3. Entraînement supervisé

1. Les poids officiels YOLOv8n pré-entraînés sur COCO initialisent la phase Hard Hat. La tête apprend deux classes sur **2 époques**, avec dix couches du backbone gelées. Cette phase tourne sur CPU.
2. Le meilleur checkpoint Hard Hat initialise la phase Construction Site Safety. Le classifieur transfère explicitement les lignes des classes casque et personne. La ligne du gilet est initialisée pour la nouvelle classe. La phase finale utilise AdamW, des lots de 8 et **12 époques** sur **NVIDIA GeForce GTX 960M**, avec l’ajustement du backbone activé.
3. La validation sélectionne le meilleur checkpoint, à l’époque **12** d’après son mAP50–95 de 19,3%. Le test intervient après cette sélection. Les époques, pertes, paramètres et scores de validation figurent dans [les journaux d’entraînement](resultats/entrainement/).

## 4. Évaluation du modèle final sur CPU

Le modèle a été évalué sur **81 images de test**. Le mAP50 moyenne l’AP des trois classes avec un seuil de recouvrement des boîtes de 0,50. Le mAP50–95 moyenne cette métrique aux seuils de 0,50 à 0,95. Les colonnes précision et rappel proviennent du calcul des courbes d’Ultralytics.

| Classe | Précision | Rappel | AP50 / mAP50 | AP50–95 / mAP50–95 |
|---|---:|---:|---:|---:|
| Moyenne | 49,7% | 43,5% | 44,5% | 19,9% |
| Casque | 70,3% | 52,2% | 60,3% | 28,4% |
| Gilet | 32,0% | 41,0% | 40,9% | 19,2% |
| Personne | 46,7% | 37,5% | 32,3% | 12,2% |

Le checkpoint intermédiaire Hard Hat obtient un **mAP50 de 16,7%** et un **mAP50–95 de 8,0%** sur son propre sous-ensemble de test de 96 images. Les deux évaluations utilisent des jeux et des classes différents. [Métriques finales complètes](resultats/test/construction-site-safety/metrics.json) · [Métriques Hard Hat](resultats/test/hard-hat-detection/metrics.json)

## 5. Conformité et vitesse

Un casque près de la tête et un gilet sur le torse entraînent le statut « Conforme visuellement » pour la personne appariée. Quand un équipement attendu manque dans une zone observable, le statut devient « À vérifier ». Les zones tronquées et les associations ambiguës peuvent donner « Indéterminé ».

L’audit a apparié **62 personnes sur 173** au seuil d’IoU 0,50 et de confiance 0,25. Il utilise les annotations de présence et d’absence explicites, attribuées aux personnes par une règle géométrique. Les dénominateurs incluent les personnes annotées auxquelles le modèle n’a associé aucune détection.

| Équipement | Présences correctement observées | Absences signalées à tort comme présence |
|---|---:|---:|
| Casque | 22 / 94 | 4 / 40 |
| Gilet | 15 / 56 | 3 / 81 |

En traitement image par image sur l’Intel Core i7-6700HQ, avec quatre threads et le modèle déjà chargé, la prédiction CPU prend **75,3 ms en médiane** et **90,2 ms au 95ᵉ percentile**. Le chronométrage comprend le prétraitement du modèle, la détection et la récupération des boîtes. La lecture des fichiers, le chargement initial du modèle et l’écriture de l’image annotée sont hors de ce chronométrage. [Audit détaillé par image](resultats/audit.json)

## Démonstration

Ces exemples illustrent des sorties sur le test. Les scores agrégés ci-dessus portent sur la partition entière.

- [Conformité visuelle](demo/sorties/conformite.jpg.annotated.jpg)
- [Indéterminé](demo/sorties/indetermine.jpg.annotated.jpg)
- [À vérifier](demo/sorties/verification.jpg.annotated.jpg)

Le rappel de la classe personne atteint 37,5% sur ce test. Une personne manquée échappe à l’évaluation de conformité. Les petites boîtes, les recouvrements et les personnes hors champ dégradent l’évaluation individuelle. Le volume du test et l’attribution géométrique des annotations d’absence limitent la portée de l’audit.
