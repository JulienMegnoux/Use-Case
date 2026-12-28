# Prédiction de la gravité des blessures — Base BAAC 2023-2025 (Département 78)

Projet ING3 Data Science — CY Tech.  
Estimation de la probabilité qu'un usager impliqué dans un accident corporel soit tué ou hospitalisé (`grav` ∈ {2, 3}), détermination du seuil optimal d'intervention pour un assureur et évaluation du coût associé.

---

## 1. Cadrage métier (1 page)

* **Utilisateur du modèle :** Plateau d'assistance corporelle et gestionnaires de sinistres graves d'un assureur automobile.
* **Moment de la prédiction ($T$) :** À l'ouverture du dossier sinistre (déclaration initiale de l'accident par l'assuré ou transmission du premier constat / appel d'assistance), avant le bilan médical consolidé.
* **Décision déclenchée :** Activation immédiate d'un parcours d'accompagnement spécialisé (avance sur frais, ergothérapeute, cellule corporelle dédiée) et constitution d'une provision financière renforcée.
* **Variables autorisées :** Uniquement les variables disponibles au moment $T$ : caractéristiques de l'accident (luminosité, agglomération, intersection, météo, type de collision), lieu (catégorie de route, régime de circulation, profil, tracé, état de surface, vitesse maximale autorisée, densité d'adresses de la commune), véhicule (catégorie, obstacle, point de choc, manœuvre) et profil de l'usager (âge, sexe, place, catégorie, trajet, équipement de sécurité). Exclusion stricte de `grav` et de toute information postérieure à l'hospitalisation.
* **Matrice de coûts (hypothèses métier) :**
  * **Faux Négatif ($FN$ — usager grave prédit non-grave) :** **10 000 €** *(retard de prise en charge médicale/sociale, aggravation des séquelles, contentieux et sous-provisionnement comptable)*.
  * **Faux Positif ($FP$ — usager non-grave prédit grave) :** **500 €** *(coût administratif d'ouverture de cellule spécialisée et mission d'expertise déclenchée à tort)*.
  * **Vrai Positif ($TP$) et Vrai Négatif ($TN$) :** **0 €** de surcoût d'erreur de décision.

## **Problématique :** Comment un assureur automobile peut-il identifier, dès la déclaration d'un accident corporel, les usagers susceptibles de présenter des blessures graves afin de prioriser leur accompagnement et de minimiser le coût des erreurs de prise en charge ?

---

## 2. Structure du dépôt

```text
├── Data/                   # Données sources BAAC (2023-2025) + BAN + API Géo (ignoré par Git)
├── data_processed/         # Tables fusionnées et features prêtes pour l'entraînement
├── notebooks/              # Exploration (6 graphiques + conclusions)
├── reports/figures/        # Graphiques exportés (seuil/coût, calibration, SHAP)
├── slides/                 # Support de soutenance (5 slides max, sans code)
├── src/
│   ├── config.py           # Chemins, département (78), graine (42), matrice de coûts
│   ├── 01_download.py      # Vérification BAAC local + téléchargement BAN 78 & API Géo
│   ├── 02_merge.py         # Filtrage dep=78, jointures strictes, contrôle des effectifs
│   ├── 03_features.py      # Nettoyage -1, âge, heure, densité adresses/km², regroupements
│   └── 04_train.py         # Split par Num_Acc, Pipelines, GLM vs GB, Seuil, Isolation Forest, SHAP
├── run_pipeline.py         # Exécution de bout en bout dans l'ordre
└── requirements.txt        # Dépendances Python
```

---

## 3. Installation et exécution

```bash
pip install -r requirements.txt
python run_pipeline.py
python notebooks/exploration_6_graphiques.py
```

---

## 4. Gouvernance (3 à 5 lignes)

Avant toute mise en production, l'assureur doit auditer la dérive des prédictions et la calibration des probabilités sur des cohortes récentes, car le modèle est entraîné sur des accidents constatés par les forces de l'ordre (biais de déclaration par rapport aux sinistres matériels/bénins). Un contrôle concret consiste à instaurer une revue mensuelle des Faux Négatifs (dossiers classés non-graves ayant finalement nécessité une hospitalisation) et un seuil de confiance minimum déclenchant une validation humaine. Enfin, la base BAAC étant anonymisée et dépourvue d'historique conducteur (bonus-malus, sinistralité passée, valeur du véhicule), ce score sert uniquement au pilotage de l'assistance post-sinistre et ne peut en aucun cas servir à tarifer une prime individuelle.
