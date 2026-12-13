# 🩺 Prédiction du risque d'Accident Vasculaire Cérébral (AVC)

**Mini-projet — Introduction à l'Intelligence Artificielle**  
**Université Mohammed VI des Sciences et de la Santé (UM6SS) — ESIM6 Rabat**  
*3e Année Licence Informatique Décisionnelle en Santé Digitale*

**Réalisé par :** Anass Ait Bassou, Othmane Benghniya, Aya Abrihmati, Saad Elidrissi El Hassan

---

## 📌 Objectif du projet

Ce projet implémente de bout en bout une chaîne complète d'apprentissage automatique supervisé appliquée à l'**aide au dépistage du risque d'Accident Vasculaire Cérébral (AVC / *Stroke*)** :

1. **Exploration et contrôle qualité des données** (`5 110` patients, `12` colonnes, fort déséquilibre de la cible avec `4,87 %` de cas positifs).
2. **Prétraitement sans fuite de données** via un `Pipeline` et un `ColumnTransformer` de `scikit-learn` après découpage stratifié (`80 %` apprentissage / `20 %` test).
3. **Entraînement, optimisation (`GridSearchCV` à 5 plis stratifiés) et comparaison de 5 algorithmes** : Arbre de Décision, Forêt Aléatoire, SVM, Régression Logistique et K Plus Proches Voisins (KNN), avec gestion du déséquilibre des classes (`class_weight="balanced"`).
4. **Application graphique interactive Streamlit** permettant d'importer un fichier CSV, d'entraîner un modèle ou de recharger instantanément le pipeline sauvegardé (`joblib`), de visualiser les performances (matrice de confusion, rapport de classification, courbe ROC / AUC) et de prédire le risque pour un nouveau patient avec un **voyant ROUGE (`POSITIF`)** ou **VERT (`NÉGATIF`)**.

> ⚠️ **Avertissement :** Cette application constitue un **outil strictement pédagogique** développé dans un cadre universitaire. Elle ne remplace en aucun cas un avis, un examen ou un diagnostic médical professionnel.

---

## 📂 Structure du dépôt

```text
.
├── analyse_et_entrainement.py          # Parties 1 & 2 : EDA, Pipeline, GridSearchCV, figures et export joblib
├── app.py                              # Partie 3 : Application web interactive Streamlit
├── requirements.txt                    # Dépendances Python du projet
├── README.md                           # Documentation d'installation et d'utilisation
├── data/
│   └── healthcare-dataset-stroke-data.csv   # Jeu de données médicales Stroke Prediction (5 110 x 12)
├── models/
│   └── modele_avc.joblib               # Pipeline complet retenu (prétraitement + modèle optimisé)
└── rapport/
    ├── rapport_avc.tex                 # Code source LaTeX du rapport académique (15–20 pages)
    ├── rapport_avc.pdf                 # Rapport final compilé au format PDF
    ├── comparaison_modeles.csv         # Tableau comparatif exporté des 5 algorithmes
    ├── resultats_modeles.json          # Métriques détaillées d'exploration et d'évaluation
    └── figures/                        # Graphiques haute résolution et captures d'écran de l'application
```

---

## ⚙️ Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/Mephystt22/prediction-avc-um6ss.git
cd prediction-avc-um6ss
```

### 2. Créer et activer un environnement virtuel Python (recommandé)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Sous Linux / macOS
# .venv\Scripts\activate         # Sous Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 🚀 Exécution

### A. Relancer l'exploration, l'entraînement et la génération des figures (Parties 1 et 2)

```bash
python analyse_et_entrainement.py
```

Ce script :
- analyse la qualité du fichier `data/healthcare-dataset-stroke-data.csv` ;
- génère les 11 figures analytiques dans `rapport/figures/` ;
- entraîne et règle les hyperparamètres des 5 algorithmes sur le jeu d'apprentissage (`GridSearchCV`, 5 plis) ;
- exporte le tableau comparatif dans `rapport/comparaison_modeles.csv` ;
- sauvegarde le meilleur pipeline complet dans `models/modele_avc.joblib`.

### B. Lancer l'application graphique Streamlit (Partie 3)

```bash
streamlit run app.py
```

L'interface s'ouvre automatiquement dans votre navigateur à l'adresse `http://localhost:8501` et permet :
1. **De charger un fichier CSV** (ou d'utiliser en un clic le jeu de données AVC intégré) et d'inspecter ses dimensions, ses premières lignes et ses valeurs manquantes.
2. **De choisir la cible, la classe positive et l'algorithme**, puis soit d'**entraîner** un nouveau modèle, soit de **recharger le modèle sauvegardé** (`models/modele_avc.joblib`), en affichant la matrice de confusion, le rapport de classification et la courbe ROC avec son AUC.
3. **De remplir le formulaire d'un nouveau patient** (champs numériques pré-remplis par la médiane, listes déroulantes pour les variables catégorielles) et d'obtenir le **voyant ROUGE (`POSITIF`)** ou **VERT (`NÉGATIF`)** accompagné de la probabilité estimée.

---

## 📊 Synthèse des performances sur le jeu de test (20 % — 1 022 patients)

| Algorithme | Hyperparamètres retenus (`GridSearchCV`) | F1 CV (5 plis) | Exactitude | Rappel (Sensibilité) | Spécificité | F1 (Test) | AUC-ROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Régression Logistique ★** | `C=0.05`, `class_weight='balanced'` | `0.2314 ± 0.0141` | `74.56 %` | **`80.00 %`** | `74.28 %` | `0.2353` | **`0.8419`** |
| **Forêt Aléatoire** | `n_estimators=300`, `max_depth=10`, `min_samples_leaf=5` | **`0.2487 ± 0.0271`** | `81.21 %` | `76.00 %` | `81.48 %` | **`0.2836`** | `0.8278` |
| **SVM** | `C=1.0`, `kernel='linear'`, `class_weight='balanced'` | `0.2212 ± 0.0129` | `73.19 %` | **`82.00 %`** | `72.74 %` | `0.2303` | **`0.8419`** |
| **Arbre de Décision** | `max_depth=10`, `min_samples_leaf=10` | `0.2226 ± 0.0215` | `79.06 %` | `60.00 %` | `80.04 %` | `0.2190` | `0.7084` |
| **KNN** | `n_neighbors=3`, `weights='distance'` | `0.0978 ± 0.0504` | `93.44 %` | `4.00 %` | `98.05 %` | `0.0563` | `0.5670` |

*(★ Modèle intégré par défaut dans `models/modele_avc.joblib` : excellent rappel de 80 %, meilleure AUC-ROC de 0,842, probabilités postérieures calibrées et interprétabilité clinique directe.)*
