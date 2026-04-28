# 🔍 Fraud Detection Pipeline

> Détection de transactions frauduleuses à l'aide d'un **DecisionTreeClassifier** optimisé par GridSearchCV — pipeline complet incluant EDA, Feature Engineering, entraînement et évaluation.

---

## 📁 Structure du projet

```
fraud-detection/
│
├── Fraud_Detection_Dataset.csv       # Dataset brut
├── fraud_detection_pipeline.py       # Script principal du pipeline
├── eda_overview.png                  # Visualisations EDA (générées à l'exécution)
├── model_results.png                 # Visualisations résultats modèle (générées à l'exécution)
└── README.md                         # Ce fichier
```

---

## 📊 Dataset

| Attribut | Détail |
|---|---|
| **Fichier** | `Fraud_Detection_Dataset.csv` |
| **Taille** | ~51 000 transactions |
| **Cible** | `Fraudulent` (0 = Légitime, 1 = Fraude) |
| **Déséquilibre** | Dataset fortement déséquilibré (faible taux de fraude) |

### Colonnes brutes

| Colonne | Type | Description |
|---|---|---|
| `Transaction_ID` | Identifiant | ID unique de la transaction (supprimé en FE) |
| `User_ID` | Identifiant | ID unique de l'utilisateur (supprimé en FE) |
| `Transaction_Amount` | Numérique | Montant de la transaction (€) |
| `Transaction_Type` | Catégoriel | Type de transaction (ATM, virement, paiement...) |
| `Time_of_Transaction` | Numérique | Heure de la transaction (0–23) |
| `Device_Used` | Catégoriel | Appareil utilisé (Mobile, Desktop, Tablet) |
| `Location` | Catégoriel | Ville de la transaction |
| `Previous_Fraudulent_Transactions` | Numérique | Nb de fraudes passées sur ce compte |
| `Account_Age` | Numérique | Ancienneté du compte (en jours) |
| `Number_of_Transactions_Last_24H` | Numérique | Volume de transactions sur les dernières 24h |
| `Payment_Method` | Catégoriel | Moyen de paiement (CB, UPI, Débit...) |
| `Fraudulent` | **Cible** | 0 = Légitime / 1 = Fraude |

---

## ⚙️ Prérequis

**Python 3.8+** requis. Installer les dépendances :

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 🚀 Lancement

```bash
python fraud_detection_pipeline.py
```

Assurez-vous que `Fraud_Detection_Dataset.csv` est dans le même répertoire que le script, ou adaptez la variable `DATASET_PATH` en tête du fichier.

---

## 🔬 Pipeline détaillé

### Étape 1 — Chargement des données

Chargement du CSV avec `pandas`, affichage des premières lignes et de la forme du dataset.

---

### Étape 2 — EDA (Exploratory Data Analysis)

Analyse exploratoire complète en 4 volets :

- **Valeurs manquantes** : identification des colonnes avec données absentes et leurs pourcentages
- **Distribution de la cible** : visualisation du déséquilibre entre transactions légitimes et frauduleuses
- **Statistiques descriptives** : moyennes, écarts-types, min/max sur toutes les colonnes numériques
- **Modalités catégorielles** : énumération des valeurs uniques pour `Transaction_Type`, `Device_Used`, `Location`, `Payment_Method`

**Visualisations générées (`eda_overview.png`) :**

| Graphique | Description |
|---|---|
| Distribution cible | Barplot Légitime vs Fraude |
| Transaction Amount | Histogramme superposé par classe |
| Heure de transaction | Distribution horaire par classe |
| Account Age | Boxplot par classe |
| Fraudes passées | Barplot groupé par classe |
| Nb transactions 24h | Boxplot par classe |
| Taux de fraude par type | Barplot horizontal |
| Taux de fraude par device | Barplot horizontal |
| Taux de fraude par paiement | Barplot horizontal |

---

### Étape 3 — Feature Engineering

#### Nettoyage
- Suppression des identifiants inutiles : `Transaction_ID`, `User_ID`
- Remplacement de `"Unknown Device"` et `"Invalid Method"` par `NaN`
- **Imputation médiane** pour les colonnes numériques (`Transaction_Amount`, `Time_of_Transaction`)
- **Imputation par la mode** pour les colonnes catégorielles

#### Nouvelles features créées

| Feature | Description | Logique |
|---|---|---|
| `Time_Bucket` | Tranche horaire | morning / afternoon / evening / night |
| `Amount_per_Tx_24H` | Montant moyen par transaction sur 24h | `Transaction_Amount / (Nb_Tx_24H + 1)` |
| `Is_New_Account` | Indicateur compte récent | 1 si ancienneté < 30 jours |
| `Fraud_Rate_Account` | Ratio fraudes / ancienneté | `Previous_Fraudulent_Transactions / (Account_Age + 1)` |
| `High_Amount` | Indicateur montant élevé | 1 si montant > 95e percentile |

---

### Étape 4 — Préparation des données

- **Label Encoding** sur toutes les variables catégorielles (dont `Time_Bucket`)
- **Train/Test split stratifié** : 80% entraînement / 20% test — la stratification préserve la proportion de fraudes
- **Normalisation** avec `StandardScaler` (fit sur le train, transform sur le test)

---

### Étape 5 — Modélisation & Hyperparamétrage

**Modèle** : `DecisionTreeClassifier` (scikit-learn)

**Stratégie de validation** : `StratifiedKFold` (5 folds, shuffle=True) — indispensable pour les datasets déséquilibrés

**Métrique d'optimisation** : `F1-score` — privilégié face au déséquilibre de classes (vs accuracy)

**Grille de recherche (GridSearchCV)** :

| Hyperparamètre | Valeurs testées | Rôle |
|---|---|---|
| `max_depth` | 5, 10, 15, 20, None | Profondeur maximale de l'arbre |
| `min_samples_split` | 2, 10, 20 | Nb min d'échantillons pour diviser un nœud |
| `min_samples_leaf` | 1, 5, 10 | Nb min d'échantillons dans une feuille |
| `criterion` | gini, entropy | Critère de division |
| `class_weight` | balanced, None | Gestion du déséquilibre de classes |

> **Total de combinaisons** : 5 × 3 × 3 × 2 × 2 = **180 configurations** testées en 5-fold cross-validation.

---

### Étape 6 — Évaluation

Métriques calculées sur le jeu de test (données jamais vues) :

- **Rapport de classification** : precision, recall, F1-score par classe
- **ROC-AUC** : mesure la capacité discriminante du modèle

---

### Étape 7 — Visualisations des résultats

**Figures générées (`model_results.png`) :**

| Graphique | Description |
|---|---|
| Matrice de confusion | Vrais/Faux Positifs et Négatifs |
| Courbe ROC | AUC avec courbe FPR vs TPR |
| Importance des features | Contribution de chaque variable (critère Gini) |
| Heatmap GridSearch | F1 moyen en CV selon `max_depth` × `min_samples_split` |
| Arbre de décision | Visualisation de l'arbre limité à depth=3 |

---

## 📈 Récapitulatif des sorties

À la fin de l'exécution, le script affiche un récapitulatif complet :

```
============================================================
  RÉCAPITULATIF FINAL
============================================================
  Taux de fraude dans le dataset : X.XX%
  Taille train / test            : XX,XXX / X,XXX
  Features utilisées             : XX
  Meilleur F1 (Cross-Validation) : X.XXXX
  ROC-AUC (test set)             : X.XXXX
  Meilleurs hyperparamètres      :
    criterion                 = ...
    max_depth                 = ...
    min_samples_leaf          = ...
    min_samples_split         = ...
    class_weight              = ...
============================================================
```

---

## 🧠 Choix techniques

| Choix | Justification |
|---|---|
| `DecisionTreeClassifier` | Interprétable, visualisable, adapté à des features mixtes |
| `class_weight="balanced"` | Compensate le déséquilibre sans sur-échantillonner |
| `StratifiedKFold` | Préserve la proportion de fraudes dans chaque fold |
| `F1-score` comme scoring | Équilibre précision et rappel sur une classe minoritaire |
| `StandardScaler` | Bonne pratique même pour les arbres ; utile si on compare avec d'autres modèles |
| Imputation médiane/mode | Robuste aux outliers vs la moyenne |

---

## 📝 Auteur

Projet réalisé dans le cadre d'un exercice de machine learning appliqué à la détection de fraude bancaire.
