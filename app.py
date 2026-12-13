#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Application Streamlit — Aide à la décision en santé (Dépistage du risque d'AVC)
Mini-projet : Introduction à l'Intelligence Artificielle (UM6SS)

Fonctionnalités (Partie 3 du cahier des charges) :
  3.1) Chargement d'un fichier CSV, affichage des dimensions, aperçu et valeurs manquantes.
  3.2) Choix de la cible, de la classe positive et de l'algorithme ; entraînement d'un
       pipeline complet ou rechargement du modèle sauvegardé (joblib.load) ; affichage
       de la matrice de confusion, du rapport de classification et de la courbe ROC/AUC.
  3.3) Formulaire patient généré dynamiquement (champs numériques initialisés à la médiane,
       listes déroulantes pour les variables catégorielles).
  3.4) Prédiction avec voyant ROUGE (« POSITIF ») ou VERT (« NÉGATIF ») et probabilité.
  3.5) Mention explicite d'outil pédagogique et gestion robuste des erreurs utilisateur.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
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
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = BASE_DIR / "data" / "healthcare-dataset-stroke-data.csv"
SAVED_MODEL_PATH = BASE_DIR / "models" / "modele_avc.joblib"
RANDOM_STATE = 42

_ST_MINOR = int(st.__version__.split(".")[1]) if "." in st.__version__ else 40
_WIDTH_STRETCH: Dict[str, Any] = (
    {"width": "stretch"} if _ST_MINOR >= 45 else {"use_container_width": True}
)

LIBELLES_FR: Dict[str, str] = {
    "gender": "gender — Sexe du patient",
    "age": "age — Âge (années)",
    "hypertension": "hypertension — Hypertension artérielle (0 = Non, 1 = Oui)",
    "heart_disease": "heart_disease — Antécédent cardiaque (0 = Non, 1 = Oui)",
    "ever_married": "ever_married — Déjà marié(e)",
    "work_type": "work_type — Type d'emploi",
    "Residence_type": "Residence_type — Milieu de résidence",
    "avg_glucose_level": "avg_glucose_level — Glycémie moyenne (mg/dL)",
    "bmi": "bmi — Indice de Masse Corporelle (kg/m²)",
    "smoking_status": "smoking_status — Statut tabagique",
}


# ============================================================================
# FONCTIONS MÉTIER (LECTURE CSV, PRÉTRAITEMENT, MODÉLISATION)
# ============================================================================


def lire_csv_robuste(source: Any) -> pd.DataFrame:
    """Lit un fichier CSV de manière robuste (détection séparateur, valeurs manquantes)."""
    na_vals = ["N/A", "NA", "n/a", "na", "null", "NULL", "?", "", " "]
    if isinstance(source, Path):
        return pd.read_csv(source, na_values=na_vals)

    # Essai avec séparateur automatique (virgule ou point-virgule)
    source.seek(0)
    try:
        df = pd.read_csv(source, sep=None, engine="python", na_values=na_vals)
    except UnicodeDecodeError:
        source.seek(0)
        df = pd.read_csv(source, sep=None, engine="python", encoding="latin-1", na_values=na_vals)
    return df


def detecter_types_colonnes(df_features: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Sépare les colonnes explicatives en numériques continues et catégorielles/binaires."""
    colonnes_num: List[str] = []
    colonnes_cat: List[str] = []
    for col in df_features.columns:
        serie = df_features[col]
        uniques = set(serie.dropna().unique().tolist())
        if pd.api.types.is_numeric_dtype(serie) and not uniques.issubset({0, 1}):
            colonnes_num.append(col)
        else:
            colonnes_cat.append(col)
    return colonnes_num, colonnes_cat


def creer_preprocesseur(colonnes_num: List[str], colonnes_cat: List[str]) -> ColumnTransformer:
    """Construit le ColumnTransformer identique à celui de la Partie 2."""
    transformeurs = []
    if colonnes_num:
        pipe_num = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformeurs.append(("num", pipe_num, colonnes_num))
    if colonnes_cat:
        pipe_cat = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformeurs.append(("cat", pipe_cat, colonnes_cat))

    return ColumnTransformer(transformers=transformeurs, remainder="drop")


def obtenir_algorithme(nom_algo: str) -> Any:
    """Retourne une instance configurée de l'algorithme supervisé choisi."""
    catalogue = {
        "Régression Logistique (pondérée)": LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Forêt Aléatoire (pondérée)": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM (noyau RBF, pondéré)": SVC(
            C=0.5,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "Arbre de Décision (pondéré)": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "K Plus Proches Voisins (KNN)": KNeighborsClassifier(
            n_neighbors=7, weights="distance"
        ),
    }
    return catalogue[nom_algo]


def evaluer_pipeline(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test_bin: pd.Series
) -> Dict[str, Any]:
    """Calcule toutes les métriques réglementaires sur le jeu de test."""
    y_pred = pipeline.predict(X_test)
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
    else:
        scores = pipeline.decision_function(X_test)
        y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    cm = confusion_matrix(y_test_bin, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    exactitude = float(accuracy_score(y_test_bin, y_pred))
    precision = float(precision_score(y_test_bin, y_pred, zero_division=0))
    rappel = float(recall_score(y_test_bin, y_pred, zero_division=0))
    specificite = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1_val = float(f1_score(y_test_bin, y_pred, zero_division=0))
    auc_val = float(roc_auc_score(y_test_bin, y_proba))
    fpr, tpr, _ = roc_curve(y_test_bin, y_proba)

    rapport_dict = classification_report(
        y_test_bin,
        y_pred,
        labels=[0, 1],
        target_names=["Négatif (0)", "Positif (1)"],
        output_dict=True,
        zero_division=0,
    )
    df_rapport = (
        pd.DataFrame(rapport_dict)
        .transpose()
        .loc[["Négatif (0)", "Positif (1)", "macro avg", "weighted avg"]]
        .rename(
            columns={
                "precision": "Précision",
                "recall": "Rappel",
                "f1-score": "F1-score",
                "support": "Effectif",
            },
            index={
                "macro avg": "Moyenne macro",
                "weighted avg": "Moyenne pondérée",
            },
        )
    )
    df_rapport["Effectif"] = df_rapport["Effectif"].astype(int)

    return {
        "cm": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "exactitude": exactitude,
        "precision": precision,
        "rappel": rappel,
        "specificite": specificite,
        "f1": f1_val,
        "auc": auc_val,
        "fpr": fpr,
        "tpr": tpr,
        "df_rapport": df_rapport,
    }


def afficher_voyant_prediction(est_positif: bool, proba_positive: float) -> None:
    """Affiche le voyant ROUGE (POSITIF) ou VERT (NÉGATIF) inspiré de la maquette."""
    pct = proba_positive * 100.0
    if est_positif:
        couleur_bord = "#c0392b"
        couleur_fond = "#fdecea"
        couleur_cercle = "#d62728"
        icone = "✕"
        mot = "POSITIF"
        sous_texte = "Risque élevé détecté — orientation vers un bilan médical recommandée."
    else:
        couleur_bord = "#1e8449"
        couleur_fond = "#eafaf1"
        couleur_cercle = "#27ae60"
        icone = "✓"
        mot = "NÉGATIF"
        sous_texte = "Faible risque estimé selon le profil renseigné."

    html_voyant = f"""
    <div style="
        border: 2.5px solid {couleur_bord};
        background-color: {couleur_fond};
        border-radius: 14px;
        padding: 20px 24px;
        display: flex;
        align-items: center;
        gap: 20px;
        margin-top: 8px;
        box-shadow: 0 3px 10px rgba(0,0,0,0.06);
    ">
        <div style="
            width: 66px;
            height: 66px;
            min-width: 66px;
            border-radius: 50%;
            background-color: {couleur_cercle};
            color: white;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 30px;
            font-weight: bold;
            box-shadow: 0 0 14px {couleur_cercle}88;
        ">{icone}</div>
        <div>
            <div style="font-size: 26px; font-weight: 800; color: {couleur_bord}; letter-spacing: 0.5px;">
                {mot}
            </div>
            <div style="font-size: 17px; font-weight: 600; color: #222; margin-top: 2px;">
                Probabilité estimée de la classe positive : <b>{pct:.1f} %</b>
            </div>
            <div style="font-size: 13.5px; color: #444; margin-top: 4px;">
                {sous_texte}
            </div>
        </div>
    </div>
    """
    st.markdown(html_voyant, unsafe_allow_html=True)


# ============================================================================
# INTERFACE GRAPHIQUE STREAMLIT
# ============================================================================


def main() -> None:
    st.set_page_config(
        page_title="Prédiction en santé — Dépistage AVC",
        page_icon="🩺",
        layout="wide",
    )

    # En-tête et bandeau d'avertissement obligatoire (3.5)
    col_t1, col_t2 = st.columns([2.2, 1.3])
    with col_t1:
        st.title("🩺 Prédiction en santé — Aide au dépistage")
        st.caption(
            "Mini-projet d'Introduction à l'Intelligence Artificielle — "
            "Licence Informatique Décisionnelle en Santé Digitale (UM6SS)"
        )
    with col_t2:
        st.warning(
            "⚠️ **Outil pédagogique : ne remplace pas un avis médical.**\n\n"
            "Cette application est destinée exclusivement à l'apprentissage "
            "supervisé et ne constitue en aucun cas un dispositif de diagnostic clinique."
        )

    st.divider()

    # Paramètre optionnel de démonstration (pour tests automatisés / captures)
    mode_demo: Optional[str] = st.query_params.get("demo")

    # ------------------------------------------------------------------
    # ÉTAPE 1 : CHARGER UN JEU DE DONNÉES (3.1)
    # ------------------------------------------------------------------
    st.subheader("1. Charger un jeu de données")

    col_up1, col_up2 = st.columns([1.5, 1.0])
    with col_up1:
        fichier_televerse = st.file_uploader(
            "Glisser un fichier CSV ici (ou parcourir vos fichiers)",
            type=["csv"],
            help="Tout jeu de données médicales de classification au format CSV.",
        )
    with col_up2:
        utiliser_defaut = st.checkbox(
            "Utiliser le jeu de données AVC de référence (`healthcare-dataset-stroke-data.csv`)",
            value=(fichier_televerse is None),
            disabled=(fichier_televerse is not None),
        )

    df: Optional[pd.DataFrame] = None
    nom_source = ""

    if fichier_televerse is not None:
        try:
            df = lire_csv_robuste(fichier_televerse)
            nom_source = fichier_televerse.name
        except Exception as exc:
            st.error(
                f"❌ Impossible de lire le fichier CSV fourni. Vérifiez son format et son encodage. "
                f"(Détail : {exc})"
            )
            st.stop()
    elif utiliser_defaut:
        if DEFAULT_CSV_PATH.exists():
            try:
                df = lire_csv_robuste(DEFAULT_CSV_PATH)
                nom_source = DEFAULT_CSV_PATH.name
            except Exception as exc:
                st.error(f"❌ Erreur lors de la lecture du jeu de données par défaut : {exc}")
                st.stop()
        else:
            st.error(
                "❌ Le fichier par défaut `data/healthcare-dataset-stroke-data.csv` est introuvable. "
                "Veuillez téléverser un fichier CSV ci-dessus."
            )
            st.stop()

    if df is None:
        st.info("👆 Veuillez charger un fichier CSV ou cocher le jeu de données AVC de référence.")
        st.stop()

    if df.empty or df.shape[1] < 2:
        st.error(
            "❌ Le fichier CSV doit contenir au moins 2 colonnes (variables explicatives + cible) "
            "et des lignes valides."
        )
        st.stop()

    # Résumé du jeu de données (dimensions, premières lignes, valeurs manquantes)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fichier actif", nom_source)
    m2.metric("Nombre de lignes", f"{df.shape[0]:,}".replace(",", " "))
    m3.metric("Nombre de colonnes", f"{df.shape[1]}")
    m4.metric("Total de valeurs manquantes (NaN)", f"{int(df.isna().sum().sum())}")

    tab_apercu, tab_manquants = st.tabs(
        ["📋 Aperçu des premières lignes", "🔎 Valeurs manquantes par colonne"]
    )
    with tab_apercu:
        st.dataframe(df.head(10), **_WIDTH_STRETCH)
    with tab_manquants:
        bilan_na = pd.DataFrame(
            {
                "Colonne": df.columns,
                "Type pandas": [str(df[c].dtype) for c in df.columns],
                "Valeurs manquantes (NaN)": [int(df[c].isna().sum()) for c in df.columns],
                "Pourcentage (%)": [
                    round(float(df[c].isna().mean() * 100), 2) for c in df.columns
                ],
                "Valeurs 'Unknown'": [
                    int((df[c].astype(str) == "Unknown").sum()) for c in df.columns
                ],
            }
        )
        st.dataframe(bilan_na, **_WIDTH_STRETCH, hide_index=True)

    # Réinitialisation de l'état si le fichier CSV change
    signature_csv = f"{nom_source}_{df.shape[0]}_{df.shape[1]}_{list(df.columns)}"
    if st.session_state.get("signature_csv") != signature_csv:
        st.session_state["signature_csv"] = signature_csv
        st.session_state.pop("etat_modele", None)

    st.divider()

    # ------------------------------------------------------------------
    # ÉTAPE 2 : PRÉTRAITER ET ENTRAÎNER / RECHARGER LE MODÈLE (3.2)
    # ------------------------------------------------------------------
    st.subheader("2. Prétraiter et entraîner le modèle")

    colonnes_dispo = list(df.columns)
    idx_cible_defaut = (
        colonnes_dispo.index("stroke") if "stroke" in colonnes_dispo else len(colonnes_dispo) - 1
    )

    c1, c2, c3 = st.columns([1.1, 1.0, 1.5])
    with c1:
        colonne_cible = st.selectbox(
            "Colonne cible à prédire",
            options=colonnes_dispo,
            index=idx_cible_defaut,
        )

    serie_cible_brute = df[colonne_cible].dropna()
    valeurs_cible = sorted(serie_cible_brute.unique().tolist(), key=lambda x: str(x))
    if len(valeurs_cible) < 2:
        st.error(
            f"❌ La colonne cible `{colonne_cible}` contient moins de 2 classes distinctes. "
            "Veuillez choisir une cible binaire valide."
        )
        st.stop()

    idx_pos_defaut = valeurs_cible.index(1) if 1 in valeurs_cible else len(valeurs_cible) - 1
    with c2:
        classe_positive = st.selectbox(
            "Classe positive (maladie / risque)",
            options=valeurs_cible,
            index=idx_pos_defaut,
        )

    with c3:
        algorithme_choisi = st.selectbox(
            "Algorithme d'apprentissage supervisé",
            options=[
                "Régression Logistique (pondérée)",
                "Forêt Aléatoire (pondérée)",
                "SVM (noyau RBF, pondéré)",
                "Arbre de Décision (pondéré)",
                "K Plus Proches Voisins (KNN)",
            ],
            index=0,
        )

    # Exclusion automatique des identifiants patients (modifiable)
    autres_colonnes = [c for c in colonnes_dispo if c != colonne_cible]
    id_par_defaut = [
        c for c in autres_colonnes if c.lower() in {"id", "patient_id", "id_patient", "index"}
    ]
    colonnes_exclues = st.multiselect(
        "Colonnes non prédictives à exclure (ex. identifiants patients)",
        options=autres_colonnes,
        default=id_par_defaut,
    )

    colonnes_explicatives = [c for c in autres_colonnes if c not in colonnes_exclues]
    if not colonnes_explicatives:
        st.error("❌ Vous devez conserver au moins une variable explicative pour entraîner un modèle.")
        st.stop()

    b_col1, b_col2 = st.columns(2)
    clic_entrainer = b_col1.button(
        "🚀 Entraîner le modèle sélectionné", type="primary", **_WIDTH_STRETCH
    )
    clic_recharger = b_col2.button(
        "📂 Recharger le modèle sauvegardé (modele_avc.joblib)",
        **_WIDTH_STRETCH,
        disabled=not SAVED_MODEL_PATH.exists(),
    )

    # En mode démonstration ou au premier chargement du dataset AVC avec modèle sauvegardé disponible
    chargement_auto_demo = (
        mode_demo in {"positif", "negatif"} and "etat_modele" not in st.session_state
    )

    if clic_entrainer:
        df_propre = df.dropna(subset=[colonne_cible]).copy()
        y_bin = (df_propre[colonne_cible] == classe_positive).astype(int)
        if y_bin.sum() < 2 or (len(y_bin) - y_bin.sum()) < 2:
            st.error(
                "❌ Effectif insuffisant dans l'une des classes (au moins 2 exemples par classe requis "
                "pour le découpage stratifié)."
            )
        else:
            X_feat = df_propre[colonnes_explicatives].copy()
            cols_num, cols_cat = detecter_types_colonnes(X_feat)
            X_train, X_test, y_train, y_test = train_test_split(
                X_feat, y_bin, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
            )
            pipe = Pipeline(
                [
                    ("preprocesseur", creer_preprocesseur(cols_num, cols_cat)),
                    ("modele", obtenir_algorithme(algorithme_choisi)),
                ]
            )
            with st.spinner("Entraînement du pipeline (prétraitement + modèle) en cours..."):
                pipe.fit(X_train, y_train)
                eval_res = evaluer_pipeline(pipe, X_test, y_test)

            st.session_state["etat_modele"] = {
                "pipeline": pipe,
                "nom_modele": algorithme_choisi,
                "source_modele": "Entraîné dans l'application",
                "cible": colonne_cible,
                "classe_positive": classe_positive,
                "colonnes_entree": colonnes_explicatives,
                "colonnes_num": cols_num,
                "colonnes_cat": cols_cat,
                "evaluation": eval_res,
                "X_reference": X_train,
            }
            st.success(f"✅ Modèle « {algorithme_choisi} » entraîné avec succès sur 80 % des données !")

    elif clic_recharger or chargement_auto_demo:
        if not SAVED_MODEL_PATH.exists():
            st.error("❌ Aucun modèle sauvegardé trouvé dans `models/modele_avc.joblib`.")
        else:
            try:
                artefact = joblib.load(SAVED_MODEL_PATH)
                cols_requises = artefact["colonnes_entree"]
                manquantes_csv = [c for c in cols_requises if c not in df.columns]
                if manquantes_csv:
                    st.error(
                        f"❌ Le fichier CSV chargé ne contient pas toutes les colonnes attendues par "
                        f"le modèle AVC sauvegardé. Colonnes absentes : {manquantes_csv}"
                    )
                elif artefact["cible"] not in df.columns:
                    st.error(
                        f"❌ La colonne cible `{artefact['cible']}` est absente du fichier CSV chargé."
                    )
                else:
                    df_propre = df.dropna(subset=[artefact["cible"]]).copy()
                    y_bin = (df_propre[artefact["cible"]] == artefact["classe_positive"]).astype(int)
                    X_feat = df_propre[cols_requises].copy()
                    X_train, X_test, _, y_test = train_test_split(
                        X_feat, y_bin, test_size=0.20, stratify=y_bin, random_state=RANDOM_STATE
                    )
                    eval_res = evaluer_pipeline(artefact["pipeline"], X_test, y_test)
                    st.session_state["etat_modele"] = {
                        "pipeline": artefact["pipeline"],
                        "nom_modele": f"{artefact['nom_modele']} (sauvegardé)",
                        "source_modele": "Rechargé via joblib.load",
                        "cible": artefact["cible"],
                        "classe_positive": artefact["classe_positive"],
                        "colonnes_entree": cols_requises,
                        "colonnes_num": artefact["colonnes_numeriques"],
                        "colonnes_cat": artefact["colonnes_categorielles"],
                        "evaluation": eval_res,
                        "X_reference": X_train,
                    }
                    if not chargement_auto_demo:
                        st.success(
                            f"✅ Modèle sauvegardé « {artefact['nom_modele']} » rechargé instantanément "
                            "sans réentraînement !"
                        )
            except Exception as exc:
                st.error(f"❌ Erreur lors du chargement du modèle sauvegardé : {exc}")

    # Affichage des résultats d'évaluation si un modèle est actif
    if "etat_modele" in st.session_state:
        etat = st.session_state["etat_modele"]
        ev = etat["evaluation"]

        st.markdown(
            f"**Modèle actif :** `{etat['nom_modele']}` ({etat['source_modele']}) — "
            f"**Cible :** `{etat['cible']}` (classe positive = `{etat['classe_positive']}`)"
        )

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Exactitude", f"{ev['exactitude']*100:.1f} %")
        k2.metric("Rappel (Sensibilité)", f"{ev['rappel']*100:.1f} %")
        k3.metric("Spécificité", f"{ev['specificite']*100:.1f} %")
        k4.metric("Précision", f"{ev['precision']*100:.1f} %")
        k5.metric("F1-score (+)", f"{ev['f1']:.3f}")
        k6.metric("AUC-ROC", f"{ev['auc']:.3f}")

        g_col1, g_col2, g_col3 = st.columns([1.0, 1.25, 1.1])

        with g_col1:
            st.markdown("**Matrice de confusion (Jeu de test)**")
            fig_cm, ax_cm = plt.subplots(figsize=(4.2, 3.6))
            annot_cm = np.array(
                [
                    [f"VN\n{ev['tn']}", f"FP\n{ev['fp']}"],
                    [f"FN\n{ev['fn']}", f"VP\n{ev['tp']}"],
                ]
            )
            sns.heatmap(
                ev["cm"],
                annot=annot_cm,
                fmt="",
                cmap="Blues",
                cbar=False,
                xticklabels=["Prédit Négatif", "Prédit Positif"],
                yticklabels=["Réel Négatif", "Réel Positif"],
                annot_kws={"fontsize": 11, "fontweight": "bold"},
                ax=ax_cm,
            )
            ax_cm.set_title("Évaluation sur 20 % (Test)", fontsize=10.5, fontweight="bold")
            fig_cm.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with g_col2:
            st.markdown("**Rapport de classification (Jeu de test)**")
            st.dataframe(
                ev["df_rapport"].style.format(
                    {
                        "Précision": "{:.3f}",
                        "Rappel": "{:.3f}",
                        "F1-score": "{:.3f}",
                        "Effectif": "{:d}",
                    }
                ),
                **_WIDTH_STRETCH,
            )

        with g_col3:
            st.markdown("**Courbe ROC et Aire sous la courbe (AUC)**")
            fig_roc, ax_roc = plt.subplots(figsize=(4.4, 3.6))
            ax_roc.plot(
                ev["fpr"],
                ev["tpr"],
                color="#d62728",
                linewidth=2.3,
                label=f"ROC (AUC = {ev['auc']:.3f})",
            )
            ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Aléatoire (0.500)")
            ax_roc.set_xlabel("1 - Spécificité (Taux FP)")
            ax_roc.set_ylabel("Sensibilité (Taux VP)")
            ax_roc.set_title("Courbe ROC (Jeu de test)", fontsize=10.5, fontweight="bold")
            ax_roc.legend(loc="lower right", fontsize=8.5)
            fig_roc.tight_layout()
            st.pyplot(fig_roc)
            plt.close(fig_roc)

        st.divider()

        # ------------------------------------------------------------------
        # ÉTAPE 3 : FORMULAIRE NOUVEAU PATIENT ET PRÉDICTION (3.3 & 3.4)
        # ------------------------------------------------------------------
        st.subheader("3. Prédire pour un nouveau patient")
        st.caption(
            "Les champs numériques sont initialisés par défaut à la **médiane** du jeu "
            "d'apprentissage, et les variables catégorielles sont proposées sous forme de "
            "**listes déroulantes**."
        )

        X_ref: pd.DataFrame = etat["X_reference"]
        cols_entree: List[str] = etat["colonnes_entree"]
        cols_num_actives: List[str] = etat["colonnes_num"]

        # Profils cliniques pré-configurés optionnels (pour démonstration rapide)
        valeurs_preremplies: Dict[str, Any] = {}
        if set(cols_entree) == set(LIBELLES_FR.keys()):
            p_col1, p_col2, p_col3 = st.columns(3)
            if p_col1.button("🟢 Pré-remplir un profil à faible risque", **_WIDTH_STRETCH):
                st.session_state["profil_demo"] = "negatif"
            if p_col2.button("🔴 Pré-remplir un profil à haut risque", **_WIDTH_STRETCH):
                st.session_state["profil_demo"] = "positif"
            if p_col3.button("🔄 Réinitialiser aux valeurs médianes", **_WIDTH_STRETCH):
                st.session_state["profil_demo"] = "mediane"

            profil_actif = mode_demo or st.session_state.get("profil_demo")
            if profil_actif == "positif":
                valeurs_preremplies = {
                    "gender": "Male",
                    "age": 76.0,
                    "hypertension": 1,
                    "heart_disease": 1,
                    "ever_married": "Yes",
                    "work_type": "Self-employed",
                    "Residence_type": "Urban",
                    "avg_glucose_level": 228.5,
                    "bmi": 34.2,
                    "smoking_status": "formerly smoked",
                }
            elif profil_actif == "negatif":
                valeurs_preremplies = {
                    "gender": "Female",
                    "age": 26.0,
                    "hypertension": 0,
                    "heart_disease": 0,
                    "ever_married": "No",
                    "work_type": "Private",
                    "Residence_type": "Urban",
                    "avg_glucose_level": 86.4,
                    "bmi": 22.8,
                    "smoking_status": "never smoked",
                }

        col_form, col_voyant = st.columns([1.75, 1.15])

        with col_form:
            with st.form("formulaire_patient"):
                grille_champs = st.columns(2)
                saisies_patient: Dict[str, Any] = {}

                for idx, col_nom in enumerate(cols_entree):
                    conteneur = grille_champs[idx % 2]
                    libelle = LIBELLES_FR.get(col_nom, col_nom)
                    serie_col = X_ref[col_nom].dropna()

                    if col_nom in cols_num_actives:
                        mediane_col = float(serie_col.median()) if not serie_col.empty else 0.0
                        min_col = max(0.0, float(serie_col.min()) * 0.5) if not serie_col.empty else 0.0
                        max_col = float(serie_col.max()) * 1.5 if not serie_col.empty else 1000.0
                        val_defaut = float(valeurs_preremplies.get(col_nom, round(mediane_col, 2)))
                        saisies_patient[col_nom] = conteneur.number_input(
                            label=libelle,
                            min_value=round(min_col, 2),
                            max_value=round(max_col, 2),
                            value=val_defaut,
                            step=0.5,
                            key=f"champ_{col_nom}_{val_defaut}",
                        )
                    else:
                        modalites = sorted(
                            serie_col.unique().tolist(), key=lambda x: str(x)
                        )
                        if not modalites:
                            modalites = ["Inconnu"]
                        mode_defaut = (
                            serie_col.mode().iloc[0] if not serie_col.mode().empty else modalites[0]
                        )
                        cible_val = valeurs_preremplies.get(col_nom, mode_defaut)
                        idx_mod = modalites.index(cible_val) if cible_val in modalites else 0

                        # Formatage lisible pour les indicateurs binaires 0/1
                        if set(modalites).issubset({0, 1}):
                            saisies_patient[col_nom] = conteneur.selectbox(
                                label=libelle,
                                options=modalites,
                                index=idx_mod,
                                format_func=lambda v: "1 — Oui" if v == 1 else "0 — Non",
                                key=f"champ_{col_nom}_{cible_val}",
                            )
                        else:
                            saisies_patient[col_nom] = conteneur.selectbox(
                                label=libelle,
                                options=modalites,
                                index=idx_mod,
                                key=f"champ_{col_nom}_{cible_val}",
                            )

                soumis = st.form_submit_button(
                    "🔍 Prédire pour ce patient", type="primary", **_WIDTH_STRETCH
                )

        with col_voyant:
            st.markdown("#### Résultat de la prédiction")
            executer_pred = soumis or (mode_demo in {"positif", "negatif"})

            if executer_pred:
                # Vérification des champs vides ou invalides (3.5)
                champs_vides = [
                    k for k, v in saisies_patient.items() if v is None or str(v).strip() == ""
                ]
                if champs_vides:
                    st.error(
                        f"❌ Veuillez renseigner tous les champs du formulaire. "
                        f"Champs manquants : {champs_vides}"
                    )
                else:
                    try:
                        df_patient = pd.DataFrame([saisies_patient])[cols_entree]
                        pipe_actif: Pipeline = etat["pipeline"]
                        pred_classe = int(pipe_actif.predict(df_patient)[0])
                        if hasattr(pipe_actif, "predict_proba"):
                            proba_pos = float(pipe_actif.predict_proba(df_patient)[0, 1])
                        else:
                            proba_pos = float(pred_classe)

                        afficher_voyant_prediction(
                            est_positif=(pred_classe == 1), proba_positive=proba_pos
                        )

                        with st.expander("📄 Voir le récapitulatif des données saisies"):
                            st.dataframe(
                                df_patient.astype(str).T.rename(columns={0: "Valeur saisie"}),
                                **_WIDTH_STRETCH,
                            )
                    except Exception as exc:
                        st.error(f"❌ Une erreur est survenue lors du calcul de la prédiction : {exc}")
            else:
                st.info(
                    "Remplissez le formulaire patient à gauche puis cliquez sur "
                    "**« Prédire pour ce patient »** pour afficher le voyant de risque."
                )
    else:
        st.info(
            "👆 Cliquez sur **« Entraîner le modèle sélectionné »** ou "
            "**« Recharger le modèle sauvegardé »** pour activer l'évaluation et le formulaire patient."
        )


if __name__ == "__main__":
    main()
