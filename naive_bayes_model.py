"""
naive_bayes_model.py
--------------------
Módulo 2: Modelo Probabilístico (Naive Bayes)

Implementa tres clasificadores Naive Bayes Gaussiano/Categórico para estimar:
  1. P(viewed_product | X)
  2. P(added_to_cart | X)
  3. P(purchased | X)

Cada modelo es entrenado sobre el subconjunto correcto del funnel:
  - Modelo 1: sobre todas las sesiones
  - Modelo 2: sobre sesiones que vieron producto
  - Modelo 3: sobre sesiones que añadieron al carrito

Incluye:
  - Codificación de variables categóricas (LabelEncoder)
  - Validación cruzada (cross_val_score)
  - Métricas: accuracy, precision, recall, F1, AUC-ROC
  - Análisis de importancia vía log-likelihood diferencial

Autor: Proyecto Funnel Analytics
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any

from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)
from sklearn.pipeline import Pipeline


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL
# ─────────────────────────────────────────────────────────────────────────────

NUMERIC_FEATURES  = ["session_time", "pages_viewed"]
CATEGORICAL_FEATURES = ["source", "device", "campaign_type"]
BINARY_FEATURES   = ["returning_user", "discount_seen"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

CV_FOLDS = 5
RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1: PREPROCESAMIENTO
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Construye la matriz de features X lista para los modelos:
    - Codifica variables categóricas con LabelEncoder
    - Variables numéricas y binarias se mantienen sin escalar
      (Gaussian NB maneja la escala nativamente)

    Returns
    -------
    X : pd.DataFrame
        Matriz de features codificada.
    encoders : dict
        Encoders ajustados para decodificación posterior.
    """
    X = df[ALL_FEATURES].copy()
    encoders: Dict[str, LabelEncoder] = {}

    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le

    # Asegurar tipos numéricos
    for col in NUMERIC_FEATURES + BINARY_FEATURES:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    return X, encoders


def get_available_features(df: pd.DataFrame) -> List[str]:
    """Devuelve solo los features disponibles en el dataframe."""
    return [f for f in ALL_FEATURES if f in df.columns]


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2: ENTRENAMIENTO Y EVALUACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def train_naive_bayes(
    X: np.ndarray,
    y: np.ndarray,
    target_name: str
) -> Tuple[GaussianNB, Dict[str, Any]]:
    """
    Entrena un modelo Gaussian Naive Bayes y evalúa con validación cruzada.

    Justificación de GaussianNB:
      - Asume independencia condicional entre features (supuesto de Naive Bayes)
      - Asume distribución gaussiana para variables continuas
      - Eficiente computacionalmente para datasets medianos
      - Interpretable: los parámetros (media, varianza) son directamente interpretables

    Parameters
    ----------
    X : np.ndarray   Matriz de features
    y : np.ndarray   Variable objetivo binaria
    target_name : str  Nombre para logging

    Returns
    -------
    model : GaussianNB  Modelo entrenado
    metrics : dict      Métricas de evaluación
    """
    model = GaussianNB()

    # Validación cruzada estratificada
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cv_accuracy = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    cv_f1       = cross_val_score(model, X, y, cv=cv, scoring="f1")
    cv_auc      = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")

    # Ajuste final sobre todo el conjunto
    model.fit(X, y)
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    metrics = {
        "target":          target_name,
        "n_samples":       len(y),
        "class_balance":   y.mean(),
        "cv_accuracy":     cv_accuracy.mean(),
        "cv_accuracy_std": cv_accuracy.std(),
        "cv_f1":           cv_f1.mean(),
        "cv_f1_std":       cv_f1.std(),
        "cv_auc":          cv_auc.mean(),
        "cv_auc_std":      cv_auc.std(),
        "train_accuracy":  accuracy_score(y, y_pred),
        "train_auc":       roc_auc_score(y, y_prob),
    }

    return model, metrics


def print_model_metrics(metrics: Dict[str, Any]) -> None:
    """Imprime métricas de evaluación del modelo de forma legible."""
    print(f"\n  ┌─ Modelo: P({metrics['target']} | X)")
    print(f"  │  Muestras    : {metrics['n_samples']:,}")
    print(f"  │  Balance clase: {metrics['class_balance']:.1%} positivos")
    print(f"  │  CV Accuracy : {metrics['cv_accuracy']:.4f} ± {metrics['cv_accuracy_std']:.4f}")
    print(f"  │  CV F1-Score : {metrics['cv_f1']:.4f} ± {metrics['cv_f1_std']:.4f}")
    print(f"  │  CV AUC-ROC  : {metrics['cv_auc']:.4f} ± {metrics['cv_auc_std']:.4f}")
    print(f"  └─ Train AUC   : {metrics['train_auc']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3: INTERPRETACIÓN DE VARIABLES
# ─────────────────────────────────────────────────────────────────────────────

def compute_feature_importance(
    model: GaussianNB,
    feature_names: List[str],
    target_name: str
) -> pd.DataFrame:
    """
    Cuantifica la contribución de cada feature al modelo Naive Bayes.

    Método: diferencia de medias entre clases normalizada por varianza combinada.
    Esta métrica es análoga al efecto que tendría cada feature en el log-likelihood
    del clasificador Naive Bayes.

    Formula:
        importancia_i = |μ_positivo_i - μ_negativo_i| / sqrt((σ²_pos_i + σ²_neg_i) / 2)

    Esto corresponde al "effect size" de Cohen's d por feature.
    """
    mu_pos  = model.theta_[1]   # medias clase positiva
    mu_neg  = model.theta_[0]   # medias clase negativa
    var_pos = model.var_[1]     # varianzas clase positiva
    var_neg = model.var_[0]     # varianzas clase negativa

    # Cohen's d por feature
    pooled_std = np.sqrt((var_pos + var_neg) / 2)
    effect_size = np.abs(mu_pos - mu_neg) / (pooled_std + 1e-10)

    df_importance = pd.DataFrame({
        "feature":      feature_names,
        "effect_size":  effect_size,
        "mu_positivo":  mu_pos,
        "mu_negativo":  mu_neg,
    }).sort_values("effect_size", ascending=False)

    return df_importance


def print_feature_importance(importance_df: pd.DataFrame, target_name: str) -> None:
    """Imprime ranking de importancia de variables."""
    print(f"\n  Importancia de features para P({target_name} | X):")
    print(f"  {'Feature':<20} {'Effect Size':>12}  {'Interpretación'}")
    print(f"  {'-'*20}   {'-'*12}  {'-'*30}")

    for _, row in importance_df.iterrows():
        bar = "●" * min(int(row["effect_size"] * 5), 20)
        interpretation = (
            f"μ+ = {row['mu_positivo']:.3f}  μ- = {row['mu_negativo']:.3f}"
        )
        print(f"  {row['feature']:<20} {row['effect_size']:>12.4f}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4: PREDICCIONES AGREGADAS
# ─────────────────────────────────────────────────────────────────────────────

def predict_probabilities(
    models: Dict[str, GaussianNB],
    X: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Genera probabilidades predichas para todas las etapas del funnel.

    Returns
    -------
    dict
        Probabilidades promedio por etapa para uso en conversión de tasas.
    """
    probs = {}
    for target, model in models.items():
        probs[target] = model.predict_proba(X)[:, 1]
    return probs


def aggregate_probabilities(
    probs: Dict[str, np.ndarray]
) -> Dict[str, float]:
    """
    Agrega probabilidades individuales en tasas globales.

    Estas tasas son las que alimentarán al modelo de EDOs.

    Justificación del promedio:
      - La tasa de transición entre etapas es la expectativa de la probabilidad
        individual bajo la distribución empírica del dataset.
      - E[P(Y=1|X)] ≈ P(Y=1) marginal, verificable contra tasas reales.
    """
    return {
        target: float(np.mean(prob_array))
        for target, prob_array in probs.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5: PIPELINE COMPLETO
# ─────────────────────────────────────────────────────────────────────────────

def run_naive_bayes_pipeline(
    df: pd.DataFrame
) -> Tuple[Dict[str, GaussianNB], Dict[str, Any], Dict[str, np.ndarray]]:
    """
    Pipeline completo de Naive Bayes para el funnel de conversión.

    Entrenamiento condicional por etapa:
      - Modelo viewed_product : todos los registros (base = visita)
      - Modelo added_to_cart  : solo los que vieron producto
      - Modelo purchased      : solo los que añadieron al carrito

    Returns
    -------
    models : dict      Modelos entrenados por etapa
    all_metrics : dict Métricas de evaluación
    probs_full : dict  Probabilidades predichas sobre dataset completo
    """
    print("\n" + "▓" * 60)
    print("  MÓDULO 2: MODELO PREDICTIVO NAIVE BAYES")
    print("▓" * 60)

    # Construir features
    X_full, encoders = build_feature_matrix(df)
    feature_names = get_available_features(df)
    X_arr = X_full[feature_names].values

    models: Dict[str, GaussianNB] = {}
    all_metrics: Dict[str, Any]   = {}
    probs_full: Dict[str, np.ndarray] = {}

    # ── Modelo 1: viewed_product (todas las visitas) ─────────────────
    print("\n── Modelo 1: P(viewed_product | X) ─────────────")
    y1 = df["viewed_product"].values
    m1, met1 = train_naive_bayes(X_arr, y1, "viewed_product")
    print_model_metrics(met1)
    imp1 = compute_feature_importance(m1, feature_names, "viewed_product")
    print_feature_importance(imp1, "viewed_product")
    models["viewed_product"] = m1
    all_metrics["viewed_product"] = met1
    probs_full["viewed_product"] = m1.predict_proba(X_arr)[:, 1]

    # ── Modelo 2: added_to_cart (condicional: vio producto) ──────────
    print("\n── Modelo 2: P(added_to_cart | X, viewed=1) ────")
    mask_p = df["viewed_product"] == 1
    df_p   = df[mask_p]
    X_p    = X_full[mask_p][feature_names].values
    y2     = df_p["added_to_cart"].values
    m2, met2 = train_naive_bayes(X_p, y2, "added_to_cart")
    print_model_metrics(met2)
    imp2 = compute_feature_importance(m2, feature_names, "added_to_cart")
    print_feature_importance(imp2, "added_to_cart")
    models["added_to_cart"] = m2
    all_metrics["added_to_cart"] = met2
    # Predecir sobre todo el dataset para tasas globales
    probs_full["added_to_cart"] = m2.predict_proba(X_arr)[:, 1]

    # ── Modelo 3: purchased (condicional: añadió al carrito) ─────────
    print("\n── Modelo 3: P(purchased | X, cart=1) ──────────")
    mask_c = df["added_to_cart"] == 1
    df_c   = df[mask_c]
    X_c    = X_full[mask_c][feature_names].values
    y3     = df_c["purchased"].values
    m3, met3 = train_naive_bayes(X_c, y3, "purchased")
    print_model_metrics(met3)
    imp3 = compute_feature_importance(m3, feature_names, "purchased")
    print_feature_importance(imp3, "purchased")
    models["purchased"] = m3
    all_metrics["purchased"] = met3
    probs_full["purchased"] = m3.predict_proba(X_arr)[:, 1]

    # ── Resumen global ───────────────────────────────────────────────
    print("\n── Resumen de modelos ───────────────────────────")
    print(f"  {'Target':<20} {'AUC-ROC':>10} {'F1-Score':>10}")
    print(f"  {'-'*20}   {'-'*10}  {'-'*10}")
    for target, met in all_metrics.items():
        print(f"  {target:<20} {met['cv_auc']:>10.4f} {met['cv_f1']:>10.4f}")

    return models, all_metrics, probs_full
