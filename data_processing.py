"""
data_processing.py
------------------
Módulo 1: Exploración y Análisis de Datos (EDA)

Responsabilidades:
  - Carga y limpieza del dataset
  - Análisis descriptivo de variables
  - Cálculo de tasas del funnel de conversión
  - Análisis por segmentos (canal, dispositivo, campaña)

Autor: Proyecto Funnel Analytics
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1: CARGA Y LIMPIEZA
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: str | Path) -> pd.DataFrame:
    """
    Carga el dataset de sesiones desde CSV.

    Parameters
    ----------
    path : str | Path
        Ruta al archivo CSV.

    Returns
    -------
    pd.DataFrame
        Dataset crudo cargado en memoria.
    """
    df = pd.read_csv(path)
    print(f"[✓] Dataset cargado: {len(df):,} filas × {df.shape[1]} columnas")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """
    Valida que el dataset tenga las columnas necesarias del funnel.

    Raises
    ------
    ValueError
        Si alguna columna obligatoria no existe en el DataFrame.
    """
    required_cols = {
        "source", "device", "session_time", "pages_viewed",
        "viewed_product", "added_to_cart", "purchased", "abandoned"
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes en el dataset: {missing}")
    print("[✓] Esquema validado correctamente.")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpieza del dataset:
    - Elimina duplicados por session_id (si existe)
    - Elimina filas con nulos en columnas esenciales
    - Fuerza tipos correctos en columnas binarias
    - Corrige inconsistencias lógicas del funnel

    Returns
    -------
    pd.DataFrame
        Dataset limpio listo para análisis.
    """
    df = df.copy()
    n_inicial = len(df)

    # ── Eliminar duplicados ──────────────────────────────────────────
    if "session_id" in df.columns:
        df = df.drop_duplicates(subset="session_id")
        print(f"  Duplicados eliminados: {n_inicial - len(df)}")

    # ── Eliminar nulos en columnas críticas ──────────────────────────
    essential = ["source", "device", "session_time", "pages_viewed",
                 "viewed_product", "added_to_cart", "purchased", "abandoned"]
    before = len(df)
    df = df.dropna(subset=essential)
    print(f"  Filas con nulos eliminadas: {before - len(df)}")

    # ── Tipos de datos ───────────────────────────────────────────────
    binary_cols = ["viewed_product", "added_to_cart", "purchased",
                   "abandoned", "returning_user", "discount_seen"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    df["session_time"] = df["session_time"].astype(int)
    df["pages_viewed"]  = df["pages_viewed"].astype(int)

    # ── Correcciones lógicas del funnel ──────────────────────────────
    # Regla 1: Si añadió al carrito, debe haber visto el producto
    mask_cart = df["added_to_cart"] == 1
    df.loc[mask_cart, "viewed_product"] = 1

    # Regla 2: Si compró, debe haber añadido al carrito
    mask_purchase = df["purchased"] == 1
    df.loc[mask_purchase, "added_to_cart"] = 1
    df.loc[mask_purchase, "viewed_product"] = 1

    # Regla 3: No puede comprar Y abandonar al mismo tiempo
    df.loc[mask_purchase, "abandoned"] = 0

    n_final = len(df)
    print(f"[✓] Limpieza completada: {n_final:,} filas válidas ({n_final/n_inicial:.1%} retenidas)")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2: ANÁLISIS DESCRIPTIVO
# ─────────────────────────────────────────────────────────────────────────────

def descriptive_stats(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Calcula estadísticas descriptivas de las variables numéricas y categóricas.

    Returns
    -------
    dict
        Diccionario con DataFrames de estadísticas descriptivas.
    """
    numeric_cols = ["session_time", "pages_viewed"]
    numeric_stats = df[numeric_cols].describe().round(2)

    categorical_cols = ["source", "device", "campaign_type"]
    cat_stats = {
        col: df[col].value_counts(normalize=True).rename("freq_%").round(4)
        for col in categorical_cols
        if col in df.columns
    }

    return {"numeric": numeric_stats, "categorical": cat_stats}


def print_descriptive_stats(stats: Dict) -> None:
    """Imprime las estadísticas descriptivas de forma legible."""
    print("\n" + "═" * 60)
    print("  ANÁLISIS DESCRIPTIVO")
    print("═" * 60)

    print("\n── Variables Numéricas ──────────────────────")
    print(stats["numeric"].to_string())

    print("\n── Variables Categóricas ────────────────────")
    for col, freq in stats["categorical"].items():
        print(f"\n  {col.upper()}:")
        for val, pct in freq.items():
            bar = "█" * int(pct * 30)
            print(f"    {val:<15} {bar:<30} {pct:.1%}")


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3: TASAS DEL FUNNEL
# ─────────────────────────────────────────────────────────────────────────────

def compute_funnel_rates(df: pd.DataFrame) -> Dict[str, float]:
    """
    Calcula las tasas de conversión en cada etapa del funnel.

    Definiciones:
      - rate_V_P: P(viewed_product)  → visitas que ven producto
      - rate_P_C: P(added_to_cart | viewed_product)  → de vistas a carrito
      - rate_C_B: P(purchased | added_to_cart)        → de carrito a compra
      - rate_C_A: P(abandoned | added_to_cart)         → abandono de carrito
      - overall:  P(purchased)                         → conversión total

    Returns
    -------
    dict
        Tasas de conversión del funnel (como probabilidades entre 0 y 1).
    """
    n_visits  = len(df)
    n_product = df["viewed_product"].sum()
    n_cart    = df["added_to_cart"].sum()
    n_purchase = df["purchased"].sum()
    n_abandon  = df["abandoned"].sum()

    rates = {
        "rate_V_P":    n_product / n_visits,
        "rate_P_C":    n_cart / n_product if n_product > 0 else 0.0,
        "rate_C_B":    n_purchase / n_cart if n_cart > 0 else 0.0,
        "rate_C_A":    n_abandon / n_cart if n_cart > 0 else 0.0,
        "overall_cvr": n_purchase / n_visits,
    }
    return rates


def print_funnel_summary(df: pd.DataFrame, rates: Dict[str, float]) -> None:
    """Imprime el resumen visual del funnel de conversión."""
    n_visits   = len(df)
    n_product  = df["viewed_product"].sum()
    n_cart     = df["added_to_cart"].sum()
    n_purchase = df["purchased"].sum()
    n_abandon  = df["abandoned"].sum()

    print("\n" + "═" * 60)
    print("  FUNNEL DE CONVERSIÓN")
    print("═" * 60)
    print(f"\n  🌐 Visitas         {n_visits:>8,}   (100.0%)")
    print(f"  👁️  Vistas producto {n_product:>8,}   ({rates['rate_V_P']:.1%})")
    print(f"  🛒 Carrito         {n_cart:>8,}   ({rates['rate_P_C']:.1%} de vistas)")
    print(f"  ✅ Compras         {n_purchase:>8,}   ({rates['rate_C_B']:.1%} de carrito)")
    print(f"  ❌ Abandonos       {n_abandon:>8,}   ({rates['rate_C_A']:.1%} de carrito)")
    print(f"\n  📊 Conversión total (V→B): {rates['overall_cvr']:.2%}")
    print("═" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4: SEGMENTACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def funnel_by_segment(df: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """
    Calcula las tasas del funnel segmentadas por una variable categórica.

    Parameters
    ----------
    df : pd.DataFrame
    segment_col : str
        Columna por la que segmentar (ej. "source", "device").

    Returns
    -------
    pd.DataFrame
        DataFrame con tasas del funnel por segmento.
    """
    records = []
    for segment, group in df.groupby(segment_col):
        n = len(group)
        n_p = group["viewed_product"].sum()
        n_c = group["added_to_cart"].sum()
        n_b = group["purchased"].sum()
        n_a = group["abandoned"].sum()

        records.append({
            segment_col:    segment,
            "sessions":     n,
            "rate_V_P":     n_p / n,
            "rate_P_C":     n_c / n_p if n_p > 0 else 0.0,
            "rate_C_B":     n_b / n_c if n_c > 0 else 0.0,
            "rate_C_A":     n_a / n_c if n_c > 0 else 0.0,
            "overall_cvr":  n_b / n,
        })

    result = pd.DataFrame(records).set_index(segment_col)
    result = result.sort_values("overall_cvr", ascending=False)

    # Formatear para display
    pct_cols = ["rate_V_P", "rate_P_C", "rate_C_B", "rate_C_A", "overall_cvr"]
    display_df = result.copy()
    for col in pct_cols:
        display_df[col] = display_df[col].map("{:.1%}".format)

    return result, display_df


def identify_bottleneck(rates: Dict[str, float]) -> Tuple[str, float]:
    """
    Identifica la etapa del funnel con mayor pérdida de usuarios.

    Returns
    -------
    tuple
        (nombre_etapa, tasa_de_pérdida)
    """
    stages = {
        "Visita → Producto":   1 - rates["rate_V_P"],
        "Producto → Carrito":  1 - rates["rate_P_C"],
        "Carrito → Compra":    rates["rate_C_A"],  # abandono
    }
    bottleneck = max(stages, key=stages.get)
    return bottleneck, stages[bottleneck]


def run_eda(data_path: str | Path) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Pipeline completo de EDA. Punto de entrada del módulo.

    Returns
    -------
    tuple
        (df_clean, funnel_rates)
    """
    print("\n" + "▓" * 60)
    print("  MÓDULO 1: EXPLORACIÓN Y ANÁLISIS DE DATOS")
    print("▓" * 60)

    df_raw = load_data(data_path)
    validate_schema(df_raw)

    print("\n── Limpieza de datos ────────────────────────")
    df_clean = clean_data(df_raw)

    print("\n── Estadísticas descriptivas ────────────────")
    stats = descriptive_stats(df_clean)
    print_descriptive_stats(stats)

    rates = compute_funnel_rates(df_clean)
    print_funnel_summary(df_clean, rates)

    print("\n── Funnel por canal (source) ─────────────────")
    raw_seg, display_seg = funnel_by_segment(df_clean, "source")
    print(display_seg.to_string())

    print("\n── Funnel por dispositivo ────────────────────")
    _, display_dev = funnel_by_segment(df_clean, "device")
    print(display_dev.to_string())

    bottleneck, loss = identify_bottleneck(rates)
    print(f"\n🔴 CUELLO DE BOTELLA: '{bottleneck}' con {loss:.1%} de pérdida")

    return df_clean, rates
