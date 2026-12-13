#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mini-projet : Introduction à l'Intelligence Artificielle (UM6SS)
Sujet : Prédiction du risque d'Accident Vasculaire Cérébral (AVC / Stroke)

Ce script couvre l'intégralité des Parties 1 et 2 du cahier des charges :
  - Partie 1 : Exploration, analyse de la qualité des données, visualisations,
               découpage stratifié 80/20 avant prétraitement et Pipeline scikit-learn.
  - Partie 2 : Entraînement de 5 algorithmes supervisés, réglage d'hyperparamètres
               par validation croisée stratifiée à 5 plis (GridSearchCV), évaluation
               complète sur le jeu de test, comparaison et sauvegarde du meilleur
               pipeline avec joblib.dump.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Configuration globale pour la reproductibilité et le style graphique
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "healthcare-dataset-stroke-data.csv"
FIGURES_DIR = BASE_DIR / "rapport" / "figures"
RESULTS_JSON_PATH = BASE_DIR / "rapport" / "resultats_modeles.json"
RESULTS_CSV_PATH = BASE_DIR / "rapport" / "comparaison_modeles.csv"
MODEL_OUTPUT_PATH = BASE_DIR / "models" / "modele_avc.joblib"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
sns.set_theme(style="whitegrid", palette="deep")


# ============================================================================
# FONCTIONS UTILITAIRES PARTAGÉES (EXPLORATION & PIPELINE)
# ============================================================================


def charger_donnees(chemin_csv: Path) -> pd.DataFrame:
    """Charge le fichier CSV en reconnaissant les chaînes représentant des valeurs manquantes."""
    valeurs_manquantes = ["N/A", "NA", "n/a", "na", "null", "NULL", "?", "", " "]
    df = pd.read_csv(chemin_csv, na_values=valeurs_manquantes)
    return df


def identifier_colonnes(df_features: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """
    Identifie automatiquement :
      - les colonnes identifiants à exclure (ex. 'id'),
      - les variables numériques continues,
      - les variables catégorielles (y compris les indicateurs binaires 0/1 comme
        hypertension et heart_disease).
    """
    colonnes_id = [
        col
        for col in df_features.columns
        if col.lower() in {"id", "patient_id", "id_patient", "index"}
    ]
    colonnes_utiles = [c for c in df_features.columns if c not in colonnes_id]

    colonnes_numeriques: List[str] = []
    colonnes_categorielles: List[str] = []

    for col in colonnes_utiles:
        serie = df_features[col]
        valeurs_uniques = set(serie.dropna().unique().tolist())
        # Une colonne numérique ne contenant que {0, 1} est une variable binaire qualitative
        if pd.api.types.is_numeric_dtype(serie) and not valeurs_uniques.issubset({0, 1}):
            colonnes_numeriques.append(col)
        else:
            colonnes_categorielles.append(col)

    return colonnes_id, colonnes_numeriques, colonnes_categorielles


def construire_preprocesseur(
    colonnes_numeriques: List[str], colonnes_categorielles: List[str]
) -> ColumnTransformer:
    """
    Construit le préprocesseur scikit-learn évitant toute fuite de données :
      - Numériques : imputation par la médiane + standardisation (StandardScaler).
      - Catégorielles : imputation par le mode + encodage One-Hot (handle_unknown='ignore').
    """
    pipeline_numerique = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    pipeline_categoriel = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocesseur = ColumnTransformer(
        transformers=[
            ("num", pipeline_numerique, colonnes_numeriques),
            ("cat", pipeline_categoriel, colonnes_categorielles),
        ],
        remainder="drop",
    )
    return preprocesseur


# ============================================================================
# PARTIE 1 : EXPLORATION, QUALITÉ DES DONNÉES ET VISUALISATIONS
# ============================================================================


def explorer_et_illustrer(df: pd.DataFrame) -> Dict:
    """Réalise l'analyse exploratoire complète (1.1 à 1.3) et génère les graphiques."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    nb_lignes, nb_colonnes = df.shape
    compte_cible = df["stroke"].value_counts().to_dict()
    prop_positifs = float(df["stroke"].mean() * 100)
    prop_negatifs = 100.0 - prop_positifs

    # Contrôle qualité (1.3)
    manquants_par_col = df.isna().sum().to_dict()
    nb_doublons_lignes = int(df.duplicated().sum())
    nb_doublons_id = int(df["id"].duplicated().sum()) if "id" in df.columns else 0
    nb_unknown_tabac = int((df["smoking_status"] == "Unknown").sum())
    nb_gender_other = int((df["gender"] == "Other").sum())

    # Vérification de valeurs impossibles (<= 0) sur variables physiologiques continues
    zeros_impossibles = {
        col: int((df[col] <= 0).sum())
        for col in ["age", "avg_glucose_level", "bmi"]
    }

    # Détection des valeurs extrêmes par la règle de l'écart interquartile (IQR)
    outliers_iqr = {}
    stats_num = {}
    for col in ["age", "avg_glucose_level", "bmi"]:
        s = df[col].dropna()
        q1, med, q3 = float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
        iqr = q3 - q1
        borne_inf, borne_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        nb_out = int(((s < borne_inf) | (s > borne_sup)).sum())
        outliers_iqr[col] = {
            "q1": round(q1, 2),
            "mediane": round(med, 2),
            "moyenne": round(float(s.mean()), 2),
            "ecart_type": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "q3": round(q3, 2),
            "borne_sup_iqr": round(borne_sup, 2),
            "nb_outliers": nb_out,
        }
        stats_num[col] = outliers_iqr[col]

    print("=" * 76)
    print("PARTIE 1 — EXPLORATION ET CONTRÔLE QUALITÉ DU JEU DE DONNÉES AVC")
    print("=" * 76)
    print(f"Dimensions brutes : {nb_lignes} lignes x {nb_colonnes} colonnes")
    print(
        f"Répartition cible (stroke) : 0 = {compte_cible.get(0, 0)} ({prop_negatifs:.2f} %) | "
        f"1 = {compte_cible.get(1, 0)} ({prop_positifs:.2f} %)"
    )
    print(f"Valeurs manquantes explicites (NaN) : {manquants_par_col}")
    print(
        f"Valeurs manquantes implicites : smoking_status='Unknown' -> "
        f"{nb_unknown_tabac} ({nb_unknown_tabac / nb_lignes * 100:.2f} %)"
    )
    print(f"Modalité rare : gender='Other' -> {nb_gender_other} observation(s)")
    print(f"Doublons : {nb_doublons_lignes} lignes dupliquées, {nb_doublons_id} ID dupliqués")
    print(f"Valeurs physiologiques <= 0 : {zeros_impossibles}")
    for col, info in outliers_iqr.items():
        print(
            f"  - {col}: moy={info['moyenne']}, méd={info['mediane']}, "
            f"[{info['min']} ; {info['max']}], outliers IQR (> {info['borne_sup_iqr']}) = {info['nb_outliers']}"
        )

    # ------------------------------------------------------------------
    # Graphique 1 : Déséquilibre de la classe cible
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    couleurs = ["#1f77b4", "#d62728"]
    categories = ["Pas d'AVC (0)", "AVC (1)"]
    effectifs = [compte_cible.get(0, 0), compte_cible.get(1, 0)]

    bars = axes[0].bar(categories, effectifs, color=couleurs, width=0.52, edgecolor="black", alpha=0.9)
    axes[0].set_title("Effectifs par classe de la cible (stroke)", fontweight="bold")
    axes[0].set_ylabel("Nombre de patients")
    axes[0].set_ylim(0, max(effectifs) * 1.15)
    for bar, eff in zip(bars, effectifs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            eff + 90,
            f"{eff} patients\n({eff / nb_lignes * 100:.2f} %)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )

    axes[1].pie(
        effectifs,
        labels=categories,
        autopct="%1.2f %%",
        startangle=15,
        colors=couleurs,
        explode=(0, 0.12),
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 10, "fontweight": "bold"},
    )
    axes[1].set_title("Proportion relative des classes", fontweight="bold")
    fig.suptitle("Analyse du fort déséquilibre de la cible (Ratio ~ 19,5 : 1)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_distribution_cible.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 2 : Qualité des données (manquants explicites & implicites)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    anomalies_labels = [
        "smoking_status = 'Unknown'\n(Manquant implicite)",
        "bmi = 'N/A' (NaN)\n(Manquant explicite)",
        "Valeurs extrêmes IQR : avg_glucose_level\n(Hyperglycémie clinique > 169,36)",
        "Valeurs extrêmes IQR : bmi\n(Obésité sévère > 47,5)",
        "gender = 'Other'\n(Modalité isolée)",
        "Doublons / Zéros impossibles",
    ]
    anomalies_counts = [
        nb_unknown_tabac,
        int(df["bmi"].isna().sum()),
        outliers_iqr["avg_glucose_level"]["nb_outliers"],
        outliers_iqr["bmi"]["nb_outliers"],
        nb_gender_other,
        nb_doublons_lignes + sum(zeros_impossibles.values()),
    ]
    couleurs_anom = ["#e67e22", "#d62728", "#2980b9", "#3498db", "#8e44ad", "#27ae60"]
    y_pos = np.arange(len(anomalies_labels))
    bars = ax.barh(y_pos, anomalies_counts, color=couleurs_anom, edgecolor="black", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(anomalies_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Nombre d'observations concernées (sur 5 110 patients)")
    ax.set_title("Bilan du contrôle qualité des données brutes", fontweight="bold")
    ax.set_xlim(0, max(anomalies_counts) * 1.22)
    for bar, val in zip(bars, anomalies_counts):
        ax.text(
            val + 25,
            bar.get_y() + bar.get_height() / 2,
            f"{val} ({val / nb_lignes * 100:.2f} %)",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_valeurs_manquantes.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 3 : Distributions des variables numériques selon la cible
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    titres_num = {
        "age": "Âge (années)",
        "avg_glucose_level": "Glycémie moyenne (mg/dL)",
        "bmi": "Indice de Masse Corporelle (kg/m²)",
    }
    for ax, (col, titre) in zip(axes, titres_num.items()):
        sns.histplot(
            data=df,
            x=col,
            hue="stroke",
            kde=True,
            stat="density",
            common_norm=False,
            palette={0: "#1f77b4", 1: "#d62728"},
            alpha=0.35,
            bins=28,
            ax=ax,
        )
        ax.set_title(titre, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Densité normalisée")
        ax.legend(title="Cible", labels=["AVC (1)", "Pas d'AVC (0)"])
    fig.suptitle("Distributions conditionnelles des variables quantitatives selon le statut AVC", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_distributions_numeriques.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 4 : Boîtes à moustaches (Boxplots & valeurs aberrantes)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    df_plot = df.copy()
    df_plot["Classe"] = df_plot["stroke"].map({0: "Pas d'AVC (0)", 1: "AVC (1)"})
    for ax, (col, titre) in zip(axes, titres_num.items()):
        sns.boxplot(
            data=df_plot,
            x="Classe",
            y=col,
            hue="Classe",
            palette={"Pas d'AVC (0)": "#5dade2", "AVC (1)": "#ec7063"},
            legend=False,
            width=0.48,
            fliersize=3,
            ax=ax,
        )
        ax.set_title(titre, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(col)
    fig.suptitle("Boîtes à moustaches des variables numériques et détection des valeurs extrêmes", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_boites_a_moustaches.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 5 : Taux d'AVC selon les variables catégorielles et cliniques
    # ------------------------------------------------------------------
    vars_cat_analyse = [
        ("hypertension", "Hypertension artérielle"),
        ("heart_disease", "Maladie cardiaque"),
        ("ever_married", "Antécédent de mariage"),
        ("work_type", "Type d'activité"),
        ("smoking_status", "Statut tabagique"),
        ("Residence_type", "Milieu de résidence"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    for ax, (col, titre) in zip(axes.flat, vars_cat_analyse):
        taux = (
            df.groupby(col, observed=False)["stroke"]
            .agg(["mean", "count"])
            .reset_index()
        )
        taux["pct"] = taux["mean"] * 100.0
        taux = taux.sort_values("pct", ascending=False)
        labels_x = [str(v) for v in taux[col]]
        bars = ax.bar(labels_x, taux["pct"], color="#2c7fb8", edgecolor="black", alpha=0.88)
        ax.axhline(prop_positifs, color="#d62728", linestyle="--", linewidth=1.2, label=f"Moyenne ({prop_positifs:.1f}%)")
        ax.set_title(titre, fontweight="bold")
        ax.set_ylabel("Prévalence AVC (%)")
        ax.set_ylim(0, max(taux["pct"].max() * 1.28, 10))
        ax.tick_params(axis="x", rotation=22)
        for bar, pct in zip(bars, taux["pct"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                pct + 0.35,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Prévalence de l'AVC (%) selon les facteurs cliniques et socio-démographiques", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_variables_categorielles.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 6 : Matrice de corrélation
    # ------------------------------------------------------------------
    df_corr = pd.DataFrame(
        {
            "age": df["age"],
            "hypertension": df["hypertension"],
            "heart_disease": df["heart_disease"],
            "ever_married (Yes)": (df["ever_married"] == "Yes").astype(int),
            "Residence (Urban)": (df["Residence_type"] == "Urban").astype(int),
            "avg_glucose_level": df["avg_glucose_level"],
            "bmi": df["bmi"],
            "stroke (Cible)": df["stroke"],
        }
    )
    corr_matrix = df_corr.corr(method="pearson")
    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.7,
        center=0,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82},
        ax=ax,
    )
    ax.set_title("Matrice de corrélation de Pearson entre les variables et la cible", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_matrice_correlation.png")
    plt.close(fig)

    return {
        "nb_lignes": nb_lignes,
        "nb_colonnes": nb_colonnes,
        "compte_cible": {str(k): int(v) for k, v in compte_cible.items()},
        "prop_positifs_pct": round(prop_positifs, 2),
        "prop_negatifs_pct": round(prop_negatifs, 2),
        "manquants_par_col": {k: int(v) for k, v in manquants_par_col.items()},
        "nb_unknown_tabac": nb_unknown_tabac,
        "pct_unknown_tabac": round(nb_unknown_tabac / nb_lignes * 100, 2),
        "nb_gender_other": nb_gender_other,
        "nb_doublons_lignes": nb_doublons_lignes,
        "nb_doublons_id": nb_doublons_id,
        "zeros_impossibles": zeros_impossibles,
        "stats_numeriques": stats_num,
    }


# ============================================================================
# PARTIE 2 : ENTRAÎNEMENT, RÉGLAGE D'HYPERPARAMÈTRES ET COMPARAISON
# ============================================================================


def entrainer_et_comparer(df: pd.DataFrame) -> Tuple[Dict, Pipeline]:
    """
    Découpe les données (80/20 stratifié AVANT prétraitement), règle au moins
    un hyperparamètre par algorithme via GridSearchCV (5 plis), évalue sur le
    jeu de test et sauvegarde le meilleur pipeline complet.
    """
    y = df["stroke"].astype(int)
    X_brut = df.drop(columns=["stroke"])

    colonnes_id, colonnes_num, colonnes_cat = identifier_colonnes(X_brut)
    X = X_brut.drop(columns=colonnes_id)

    # 1.5) Séparation Apprentissage / Test (80 / 20) stratifiée AVANT tout calcul
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\n" + "=" * 76)
    print("PARTIE 2 — DÉCOUPAGE STRATIFIÉ, GRIDSEARCHCV (5 PLIS) ET ÉVALUATION TEST")
    print("=" * 76)
    print(f"Colonnes identifiants supprimées : {colonnes_id}")
    print(f"Variables numériques ({len(colonnes_num)}) : {colonnes_num}")
    print(f"Variables catégorielles/binaires ({len(colonnes_cat)}) : {colonnes_cat}")
    print(
        f"Jeu d'apprentissage : {X_train.shape[0]} lignes "
        f"({y_train.sum()} AVC = {y_train.mean() * 100:.2f} %)"
    )
    print(
        f"Jeu de test         : {X_test.shape[0]} lignes "
        f"({y_test.sum()} AVC = {y_test.mean() * 100:.2f} %)"
    )

    # Étude pédagogique de l'impact du rééquilibrage (class_weight=None vs 'balanced')
    comparaison_poids = []
    for nom_poids, cw in [("Sans pondération (None)", None), ("Avec class_weight='balanced'", "balanced")]:
        for nom_m, clf_m in [
            ("Régression Logistique", LogisticRegression(class_weight=cw, max_iter=1000, random_state=RANDOM_STATE)),
            ("Forêt Aléatoire", RandomForestClassifier(n_estimators=200, max_depth=8, class_weight=cw, random_state=RANDOM_STATE)),
            ("SVM (RBF)", SVC(class_weight=cw, probability=True, random_state=RANDOM_STATE)),
        ]:
            pipe_tmp = Pipeline(
                [("preprocesseur", construire_preprocesseur(colonnes_num, colonnes_cat)), ("modele", clf_m)]
            )
            pipe_tmp.fit(X_train, y_train)
            y_p = pipe_tmp.predict(X_test)
            comparaison_poids.append(
                {
                    "modele": nom_m,
                    "strategie": nom_poids,
                    "rappel": float(recall_score(y_test, y_p, zero_division=0)),
                    "f1": float(f1_score(y_test, y_p, zero_division=0)),
                }
            )

    df_poids = pd.DataFrame(comparaison_poids)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    sns.barplot(
        data=df_poids,
        x="modele",
        y="rappel",
        hue="strategie",
        palette=["#95a5a6", "#d62728"],
        ax=axes[0],
    )
    axes[0].set_title("Impact sur le Rappel (Sensibilité)", fontweight="bold")
    axes[0].set_ylabel("Rappel sur le jeu de test")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0, 1.0)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)

    sns.barplot(
        data=df_poids,
        x="modele",
        y="f1",
        hue="strategie",
        palette=["#95a5a6", "#1f77b4"],
        ax=axes[1],
    )
    axes[1].set_title("Impact sur le F1-score (classe positive)", fontweight="bold")
    axes[1].set_ylabel("F1-score sur le jeu de test")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, 0.55)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f", padding=3, fontsize=8.5)

    fig.suptitle(
        "Nécessité de la pondération des classes (class_weight='balanced') face à 4,87 % de positifs",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_impact_reequilibrage.png")
    plt.close(fig)

    # Définition des 5 algorithmes et de leurs grilles d'hyperparamètres (2.1 & 2.3)
    cv_5plis = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    configurations_modeles = {
        "Arbre de Décision": {
            "estimateur": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            "grille": {
                "modele__max_depth": [3, 4, 5, 6, 8, 10],
                "modele__min_samples_leaf": [5, 10, 20, 30],
            },
        },
        "Forêt Aléatoire": {
            "estimateur": RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            ),
            "grille": {
                "modele__n_estimators": [100, 200, 300],
                "modele__max_depth": [4, 6, 8, 10],
                "modele__min_samples_leaf": [5, 10],
            },
        },
        "SVM": {
            "estimateur": SVC(
                class_weight="balanced", probability=True, random_state=RANDOM_STATE
            ),
            "grille": {
                "modele__C": [0.1, 0.5, 1.0, 2.0, 5.0],
                "modele__kernel": ["rbf", "linear"],
            },
        },
        "Régression Logistique": {
            "estimateur": LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
            ),
            "grille": {
                "modele__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            },
        },
        "KNN": {
            "estimateur": KNeighborsClassifier(),
            "grille": {
                "modele__n_neighbors": [3, 5, 7, 11, 15],
                "modele__weights": ["uniform", "distance"],
            },
        },
    }

    resultats_modeles = {}
    pipelines_optimises: Dict[str, Pipeline] = {}
    courbes_roc_data = {}

    for nom_modele, cfg in configurations_modeles.items():
        pipeline = Pipeline(
            steps=[
                ("preprocesseur", construire_preprocesseur(colonnes_num, colonnes_cat)),
                ("modele", cfg["estimateur"]),
            ]
        )

        # Réglage sur le jeu d'apprentissage uniquement par validation croisée 5 plis sur F1
        recherche = GridSearchCV(
            estimator=pipeline,
            param_grid=cfg["grille"],
            scoring="f1",
            cv=cv_5plis,
            n_jobs=-1,
            refit=True,
        )
        recherche.fit(X_train, y_train)

        meilleur_pipe = recherche.best_estimator_
        pipelines_optimises[nom_modele] = meilleur_pipe

        best_idx = recherche.best_index_
        f1_cv_mean = float(recherche.cv_results_["mean_test_score"][best_idx])
        f1_cv_std = float(recherche.cv_results_["std_test_score"][best_idx])

        # Évaluation sur le jeu de test (jamais vu pendant le réglage)
        y_pred = meilleur_pipe.predict(X_test)
        y_proba = meilleur_pipe.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        exactitude = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, zero_division=0))
        rappel = float(recall_score(y_test, y_pred, zero_division=0))
        specificite = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1_test = float(f1_score(y_test, y_pred, zero_division=0))
        auc_roc = float(roc_auc_score(y_test, y_proba))
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        courbes_roc_data[nom_modele] = (fpr, tpr, auc_roc)

        params_propres = {
            k.replace("modele__", ""): v for k, v in recherche.best_params_.items()
        }

        coherence_proba = float(np.mean(y_pred == (y_proba >= 0.5)))

        resultats_modeles[nom_modele] = {
            "meilleurs_hyperparametres": params_propres,
            "f1_cv_5plis_moyenne": round(f1_cv_mean, 4),
            "f1_cv_5plis_std": round(f1_cv_std, 4),
            "exactitude_test": round(exactitude, 4),
            "precision_test": round(precision, 4),
            "rappel_sensibilite_test": round(rappel, 4),
            "specificite_test": round(specificite, 4),
            "f1_test": round(f1_test, 4),
            "auc_roc_test": round(auc_roc, 4),
            "coherence_seuil_proba": round(coherence_proba, 4),
            "matrice_confusion": {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)},
            "rapport_classification": classification_report(
                y_test, y_pred, target_names=["Pas d'AVC (0)", "AVC (1)"], zero_division=0
            ),
        }

        print(f"\n--- {nom_modele} ---")
        print(f"Meilleurs hyperparamètres : {params_propres}")
        print(f"F1 Validation Croisée (5 plis, train) : {f1_cv_mean:.4f} ± {f1_cv_std:.4f}")
        print(
            f"Test -> Exactitude={exactitude:.4f} | Précision={precision:.4f} | "
            f"Rappel={rappel:.4f} | Spécificité={specificite:.4f} | F1={f1_test:.4f} | AUC={auc_roc:.4f}"
        )
        print(f"Matrice de confusion : VN={tn}, FP={fp}, FN={fn}, VP={tp}")

    # ------------------------------------------------------------------
    # Sélection du meilleur modèle pour l'application de dépistage (2.4)
    # En dépistage d'AVC, un faux négatif est critique : on privilégie
    # Rappel élevé, AUC-ROC et F1-score, tout en exigeant une spécificité >= 0,65
    # et des probabilités calibrées cohérentes avec la décision affichée dans
    # l'interface (coherence_seuil_proba >= 0,95, ce qui écarte le biais du
    # Platt scaling non pondéré de SVC lorsque class_weight='balanced').
    # ------------------------------------------------------------------
    def score_depistage(nom: str) -> float:
        r = resultats_modeles[nom]
        if r["specificite_test"] < 0.65 or r["coherence_seuil_proba"] < 0.95:
            return -1.0
        return (
            0.40 * r["rappel_sensibilite_test"]
            + 0.35 * r["auc_roc_test"]
            + 0.25 * r["f1_cv_5plis_moyenne"]
        )

    meilleur_nom = max(resultats_modeles.keys(), key=score_depistage)
    meilleur_pipeline = pipelines_optimises[meilleur_nom]

    print("\n" + "=" * 76)
    print(f"MODÈLE RETENU POUR L'APPLICATION : {meilleur_nom}")
    print("=" * 76)

    # Export du tableau comparatif en CSV
    lignes_csv = []
    for nom, r in resultats_modeles.items():
        lignes_csv.append(
            {
                "Algorithme": nom,
                "Meilleurs hyperparamètres": str(r["meilleurs_hyperparametres"]),
                "F1 CV (5 plis)": f"{r['f1_cv_5plis_moyenne']:.4f} ± {r['f1_cv_5plis_std']:.4f}",
                "Exactitude": r["exactitude_test"],
                "Précision": r["precision_test"],
                "Rappel (Sensibilité)": r["rappel_sensibilite_test"],
                "Spécificité": r["specificite_test"],
                "F1-score (Test)": r["f1_test"],
                "AUC-ROC": r["auc_roc_test"],
                "VP": r["matrice_confusion"]["VP"],
                "FN": r["matrice_confusion"]["FN"],
                "FP": r["matrice_confusion"]["FP"],
                "VN": r["matrice_confusion"]["VN"],
            }
        )
    pd.DataFrame(lignes_csv).to_csv(RESULTS_CSV_PATH, index=False)

    # ------------------------------------------------------------------
    # Graphique 8 : Matrices de confusion des 5 algorithmes
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    for ax, (nom, r) in zip(axes.flat, resultats_modeles.items()):
        mc = r["matrice_confusion"]
        mat = np.array([[mc["VN"], mc["FP"]], [mc["FN"], mc["VP"]]])
        annot = np.array(
            [
                [f"VN\n{mc['VN']}", f"FP\n{mc['FP']}"],
                [f"FN\n{mc['FN']}", f"VP\n{mc['VP']}"],
            ]
        )
        sns.heatmap(
            mat,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Prédit 0", "Prédit 1"],
            yticklabels=["Réel 0", "Réel 1"],
            annot_kws={"fontsize": 11, "fontweight": "bold"},
            ax=ax,
        )
        titre_mc = f"{nom}\n(Rappel={r['rappel_sensibilite_test']*100:.1f}% | F1={r['f1_test']:.3f})"
        if nom == meilleur_nom:
            titre_mc = "★ " + titre_mc
        ax.set_title(titre_mc, fontweight="bold")
    axes.flat[-1].axis("off")
    fig.suptitle("Matrices de confusion sur le jeu de test (1 022 patients, dont 50 AVC)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_matrices_confusion.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 9 : Courbes ROC comparées sur le jeu de test
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    palette_roc = ["#e67e22", "#2ecc71", "#9b59b6", "#d62728", "#34495e"]
    for (nom, (fpr, tpr, auc_val)), coul in zip(courbes_roc_data.items(), palette_roc):
        lw = 2.8 if nom == meilleur_nom else 1.8
        suffixe = " [Modèle retenu]" if nom == meilleur_nom else ""
        ax.plot(fpr, tpr, linewidth=lw, color=coul, label=f"{nom} (AUC = {auc_val:.3f}){suffixe}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Classifieur aléatoire (AUC = 0.500)")
    ax.set_xlabel("Taux de Faux Positifs (1 - Spécificité)")
    ax.set_ylabel("Taux de Vrais Positifs (Rappel / Sensibilité)")
    ax.set_title("Courbes ROC comparées des 5 algorithmes sur le jeu de test", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig9_courbes_roc.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 10 : Comparaison multi-métriques des 5 modèles
    # ------------------------------------------------------------------
    lignes_plot = []
    for nom, r in resultats_modeles.items():
        for metrique, cle in [
            ("Rappel (Sensibilité)", "rappel_sensibilite_test"),
            ("Spécificité", "specificite_test"),
            ("AUC-ROC", "auc_roc_test"),
            ("F1 (Test)", "f1_test"),
            ("F1 (CV 5 plis)", "f1_cv_5plis_moyenne"),
        ]:
            lignes_plot.append({"Algorithme": nom, "Métrique": metrique, "Score": r[cle]})
    df_comp_plot = pd.DataFrame(lignes_plot)
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    sns.barplot(
        data=df_comp_plot,
        x="Algorithme",
        y="Score",
        hue="Métrique",
        palette=["#d62728", "#2980b9", "#27ae60", "#8e44ad", "#f39c12"],
        ax=ax,
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (entre 0 et 1)")
    ax.set_xlabel("")
    ax.set_title("Synthèse comparative des performances sur le jeu de test et en validation croisée", fontweight="bold")
    ax.legend(loc="upper right", ncol=3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig10_comparaison_metriques.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graphique 11 : Interprétabilité médicale (Importance des variables)
    # ------------------------------------------------------------------
    pipe_rf = pipelines_optimises["Forêt Aléatoire"]
    noms_features = pipe_rf.named_steps["preprocesseur"].get_feature_names_out()
    noms_propres = [
        n.replace("num__", "").replace("cat__", "") for n in noms_features
    ]
    importances_rf = pipe_rf.named_steps["modele"].feature_importances_
    idx_tri = np.argsort(importances_rf)[::-1][:12]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    axes[0].barh(
        [noms_propres[i] for i in idx_tri][::-1],
        importances_rf[idx_tri][::-1],
        color="#2c7fb8",
        edgecolor="black",
    )
    axes[0].set_title("Importance des variables (Forêt Aléatoire)", fontweight="bold")
    axes[0].set_xlabel("Importance relative (Gini)")

    pipe_lr = pipelines_optimises["Régression Logistique"]
    noms_lr = [
        n.replace("num__", "").replace("cat__", "")
        for n in pipe_lr.named_steps["preprocesseur"].get_feature_names_out()
    ]
    coefs_lr = pipe_lr.named_steps["modele"].coef_[0]
    idx_lr = np.argsort(np.abs(coefs_lr))[::-1][:12]
    couleurs_lr = ["#d62728" if coefs_lr[i] > 0 else "#1f77b4" for i in idx_lr[::-1]]
    axes[1].barh(
        [noms_lr[i] for i in idx_lr][::-1],
        [coefs_lr[i] for i in idx_lr][::-1],
        color=couleurs_lr,
        edgecolor="black",
    )
    axes[1].axvline(0, color="black", linewidth=0.9)
    axes[1].set_title("Coefficients (Régression Logistique)", fontweight="bold")
    axes[1].set_xlabel("Poids standardisé (> 0 : risque accru)")

    fig.suptitle("Interprétabilité clinique des modèles : facteurs déterminants du risque d'AVC", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.99, 0.96])
    fig.savefig(FIGURES_DIR / "fig11_importance_variables.png")
    plt.close(fig)

    # 2.5) Sauvegarde du meilleur modèle (prétraitement inclus) avec joblib.dump
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    artefact_sauvegarde = {
        "pipeline": meilleur_pipeline,
        "nom_modele": meilleur_nom,
        "cible": "stroke",
        "classe_positive": 1,
        "colonnes_entree": list(X.columns),
        "colonnes_numeriques": colonnes_num,
        "colonnes_categorielles": colonnes_cat,
        "colonnes_exclues": colonnes_id,
        "metriques_test": resultats_modeles[meilleur_nom],
    }
    joblib.dump(artefact_sauvegarde, MODEL_OUTPUT_PATH)
    print(f"Modèle complet sauvegardé avec succès dans : {MODEL_OUTPUT_PATH}")

    return (
        {
            "decoupage": {
                "n_train": int(X_train.shape[0]),
                "n_test": int(X_test.shape[0]),
                "positifs_train": int(y_train.sum()),
                "positifs_test": int(y_test.sum()),
                "colonnes_exclues": colonnes_id,
                "colonnes_numeriques": colonnes_num,
                "colonnes_categorielles": colonnes_cat,
            },
            "comparaison_ponderation": comparaison_poids,
            "modeles": resultats_modeles,
            "modele_retenu": meilleur_nom,
        },
        meilleur_pipeline,
    )


def main() -> None:
    df = charger_donnees(DATA_PATH)
    bilan_exploration = explorer_et_illustrer(df)
    bilan_modeles, _ = entrainer_et_comparer(df)

    synthese_complete = {
        "exploration": bilan_exploration,
        "entrainement": bilan_modeles,
    }
    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(synthese_complete, f, ensure_ascii=False, indent=2)
    print(f"Synthèse JSON exportée dans : {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    main()
