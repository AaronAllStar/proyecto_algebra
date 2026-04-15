"""
rate_conversion.py
------------------
Módulo 3: Conversión de Probabilidades → Tasas de Transición

Transforma las probabilidades del modelo Naive Bayes en tasas
que alimentan el sistema de Ecuaciones Diferenciales Ordinarias (EDOs).

FUNDAMENTO MATEMÁTICO:
─────────────────────
Las EDOs modelan flujos continuos entre estados del funnel.
La tasa de transición λ_{A→B} representa la fracción de la población
en el estado A que transita al estado B por unidad de tiempo.

Relación probabilidad → tasa:
  Si P(evento) = p en una sesión de duración Δt,
  entonces la tasa por unidad de tiempo es:
      λ = -ln(1 - p) / Δt    [tasa de Poisson / proceso exponencial]

  Para p pequeñas: λ ≈ p / Δt  (aproximación de primer orden)

Para este modelo usamos la aproximación exacta con ln para mayor
precisión estadística.

SUPUESTOS CLAVE:
───────────────
  1. Tasa constante por periodo de tiempo (homogeneidad temporal)
  2. Independencia entre transiciones (supuesto Markoviano)
  3. Unidad de tiempo: 1 día (t representa días)
  4. Flujo de visitas entrante estimado del promedio diario histórico

Autor: Proyecto Funnel Analytics
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

# Duración de sesión promedio en horas → fracción del día
DEFAULT_SESSION_DURATION_HOURS = 0.5   # 30 minutos promedio por sesión
HOURS_PER_DAY = 24.0
DELTA_T = DEFAULT_SESSION_DURATION_HOURS / HOURS_PER_DAY  # fracción del día


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1: CONVERSIÓN PROBABILIDAD → TASA
# ─────────────────────────────────────────────────────────────────────────────

def prob_to_rate(p: float, delta_t: float = DELTA_T) -> float:
    """
    Convierte una probabilidad de evento en una tasa continua (por día).

    Derivación:
      En un proceso de Poisson, la probabilidad de NO ocurrencia en Δt es:
          P(no_evento) = e^{-λ·Δt}
      Por tanto:
          1 - p = e^{-λ·Δt}
          λ = -ln(1 - p) / Δt

    Parameters
    ----------
    p : float       Probabilidad del evento en una sesión [0, 1)
    delta_t : float Duración de la sesión como fracción del día

    Returns
    -------
    float
        Tasa de transición λ en unidades de [1/día].
    """
    # Clamping para evitar log(0) o log(negativo)
    p_clamped = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.log(1.0 - p_clamped) / delta_t


def rate_to_prob(lam: float, delta_t: float = DELTA_T) -> float:
    """
    Inversa: convierte una tasa en probabilidad de evento.

    P(evento en Δt) = 1 - e^{-λ·Δt}
    """
    return 1.0 - np.exp(-lam * delta_t)


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2: ESTIMACIÓN DE TASAS DEL FUNNEL
# ─────────────────────────────────────────────────────────────────────────────

def estimate_entry_rate(df: pd.DataFrame, days_in_dataset: int = 30) -> float:
    """
    Estima la tasa de entrada de visitas α [visitas/día].

    Método: total de sesiones dividido por el número de días del dataset.
    Si no hay columna de fecha, se asume que el dataset cubre 30 días.

    Parameters
    ----------
    df : pd.DataFrame
    days_in_dataset : int  Días que abarca el dataset (por defecto 30)

    Returns
    -------
    float
        Tasa de entrada α en [visitas/día].
    """
    n_sessions = len(df)
    alpha = n_sessions / days_in_dataset
    return alpha


def compute_transition_rates(
    funnel_rates: Dict[str, float],
    df: pd.DataFrame,
    days_in_dataset: int = 30,
    use_poisson_conversion: bool = True,
) -> Dict[str, float]:
    """
    Convierte las tasas empíricas del funnel en tasas de transición para las EDOs.

    Parámetros del sistema de EDOs:
    ┌─────────────────────────────────────────────────────────────────┐
    │  dV/dt = α  - λ_VP · V  - μ_V · V                             │
    │  dP/dt = λ_VP · V  - λ_PC · P  - μ_P · P                     │
    │  dC/dt = λ_PC · P  - λ_CB · C  - λ_CA · C                    │
    │  dA/dt = λ_CA · C                                              │
    │  dB/dt = λ_CB · C                                              │
    └─────────────────────────────────────────────────────────────────┘

    Donde:
      α    = tasa de entrada de visitas  [visitas/día]
      λ_VP = tasa Visita → Producto      [1/día]
      λ_PC = tasa Producto → Carrito     [1/día]
      λ_CB = tasa Carrito → Compra       [1/día]
      λ_CA = tasa Carrito → Abandono     [1/día]
      μ_V  = tasa de salida de V sin producto  [1/día]   (≈ 1 - rate_V_P)
      μ_P  = tasa de salida de P sin carrito   [1/día]   (≈ 1 - rate_P_C)

    Parameters
    ----------
    funnel_rates : dict    Tasas empíricas de data_processing.py
    use_poisson_conversion : bool
        True  → usar conversión exacta -ln(1-p)/Δt
        False → usar aproximación lineal p/Δt

    Returns
    -------
    dict
        Diccionario de tasas de transición para el sistema de EDOs.
    """
    p_vp = funnel_rates["rate_V_P"]   # P(vista_producto | visita)
    p_pc = funnel_rates["rate_P_C"]   # P(carrito | vista_producto)
    p_cb = funnel_rates["rate_C_B"]   # P(compra | carrito)
    p_ca = funnel_rates["rate_C_A"]   # P(abandono | carrito)

    if use_poisson_conversion:
        lam_VP = prob_to_rate(p_vp)
        lam_PC = prob_to_rate(p_pc)
        lam_CB = prob_to_rate(p_cb)
        lam_CA = prob_to_rate(p_ca)
    else:
        # Aproximación lineal (útil para comparación)
        lam_VP = p_vp / DELTA_T
        lam_PC = p_pc / DELTA_T
        lam_CB = p_cb / DELTA_T
        lam_CA = p_ca / DELTA_T

    # Tasas de salida "sin acción" (usuarios que abandonan sin convertir)
    # mu_V: usuarios que salen de V sin ver producto
    mu_V = prob_to_rate(1 - p_vp) if use_poisson_conversion else (1 - p_vp) / DELTA_T
    # mu_P: usuarios que salen de P sin añadir al carrito
    mu_P = prob_to_rate(1 - p_pc) if use_poisson_conversion else (1 - p_pc) / DELTA_T

    # Tasa de entrada
    alpha = estimate_entry_rate(df, days_in_dataset)

    rates = {
        "alpha":  alpha,    # [visitas/día]
        "lam_VP": lam_VP,   # [1/día]
        "lam_PC": lam_PC,   # [1/día]
        "lam_CB": lam_CB,   # [1/día]
        "lam_CA": lam_CA,   # [1/día]
        "mu_V":   mu_V,     # [1/día]
        "mu_P":   mu_P,     # [1/día]
    }
    return rates


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3: ESTADO ESTACIONARIO ANALÍTICO
# ─────────────────────────────────────────────────────────────────────────────

def compute_steady_state(rates: Dict[str, float]) -> Dict[str, float]:
    """
    Calcula el estado estacionario del sistema de EDOs (dX/dt = 0 para todos).

    Derivación analítica:
      En equilibrio:
        V* = α / (λ_VP + μ_V)
        P* = λ_VP · V* / (λ_PC + μ_P)
        C* = λ_PC · P* / (λ_CB + λ_CA)

      A y B acumulan indefinidamente (estados absorbentes),
      pero sus tasas de flujo en equilibrio son:
        dA/dt* = λ_CA · C*     (flujo de absorción)
        dB/dt* = λ_CB · C*     (flujo de compras)

    Returns
    -------
    dict
        Valores de equilibrio V*, P*, C* y flujos dA/dt*, dB/dt*.
    """
    α   = rates["alpha"]
    lVP = rates["lam_VP"]
    lPC = rates["lam_PC"]
    lCB = rates["lam_CB"]
    lCA = rates["lam_CA"]
    μV  = rates["mu_V"]
    μP  = rates["mu_P"]

    V_star = α / (lVP + μV)
    P_star = (lVP * V_star) / (lPC + μP)
    C_star = (lPC * P_star) / (lCB + lCA)

    steady_state = {
        "V_star":         V_star,
        "P_star":         P_star,
        "C_star":         C_star,
        "dA_dt_star":     lCA * C_star,   # flujo de abandono en equilibrio
        "dB_dt_star":     lCB * C_star,   # flujo de compras en equilibrio
        "daily_purchases": lCB * C_star,
    }
    return steady_state


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4: SENSIBILIDAD DE TASAS
# ─────────────────────────────────────────────────────────────────────────────

def sensitivity_analysis(
    base_rates: Dict[str, float],
    delta_pct: float = 0.10
) -> pd.DataFrame:
    """
    Análisis de sensibilidad: ¿qué tasa impacta más las compras diarias?

    Para cada tasa, calcula el cambio % en compras diarias al modificar
    esa tasa en ±delta_pct%.

    Returns
    -------
    pd.DataFrame
        Elasticidades de compras respecto a cada tasa.
    """
    base_ss  = compute_steady_state(base_rates)
    base_purchases = base_ss["daily_purchases"]

    records = []
    rate_keys = ["lam_VP", "lam_PC", "lam_CB", "lam_CA", "alpha"]

    for key in rate_keys:
        # Impacto positivo
        rates_up = base_rates.copy()
        rates_up[key] = base_rates[key] * (1 + delta_pct)
        ss_up = compute_steady_state(rates_up)

        # Impacto negativo
        rates_dn = base_rates.copy()
        rates_dn[key] = base_rates[key] * (1 - delta_pct)
        ss_dn = compute_steady_state(rates_dn)

        elasticity = (
            (ss_up["daily_purchases"] - ss_dn["daily_purchases"])
            / (2 * delta_pct * base_purchases)
        )
        records.append({
            "parametro":          key,
            "valor_base":         base_rates[key],
            "compras_base":       base_purchases,
            "compras_+10%":       ss_up["daily_purchases"],
            "compras_-10%":       ss_dn["daily_purchases"],
            "elasticidad":        elasticity,
            "impacto_positivo":   (ss_up["daily_purchases"] - base_purchases) / base_purchases,
        })

    df_sens = pd.DataFrame(records).sort_values("elasticidad", ascending=False)
    return df_sens


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5: PIPELINE COMPLETO
# ─────────────────────────────────────────────────────────────────────────────

def run_rate_conversion(
    df: pd.DataFrame,
    funnel_rates: Dict[str, float]
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Pipeline completo de conversión de tasas.

    Returns
    -------
    transition_rates : dict   Tasas para las EDOs
    steady_state     : dict   Estado estacionario analítico
    """
    print("\n" + "▓" * 60)
    print("  MÓDULO 3: CONVERSIÓN PROBABILIDADES → TASAS")
    print("▓" * 60)

    print("\n── Probabilities → Rates (Poisson conversion) ──")
    print(f"  Δt (sesión en días)  = {DELTA_T:.4f}")
    print(f"  P(VP) = {funnel_rates['rate_V_P']:.4f}  →  λ_VP = {prob_to_rate(funnel_rates['rate_V_P']):.4f} [/día]")
    print(f"  P(PC) = {funnel_rates['rate_P_C']:.4f}  →  λ_PC = {prob_to_rate(funnel_rates['rate_P_C']):.4f} [/día]")
    print(f"  P(CB) = {funnel_rates['rate_C_B']:.4f}  →  λ_CB = {prob_to_rate(funnel_rates['rate_C_B']):.4f} [/día]")
    print(f"  P(CA) = {funnel_rates['rate_C_A']:.4f}  →  λ_CA = {prob_to_rate(funnel_rates['rate_C_A']):.4f} [/día]")

    transition_rates = compute_transition_rates(funnel_rates, df)

    print("\n── Tasas de Transición Resultantes ─────────────")
    for name, val in transition_rates.items():
        unit = "[visitas/día]" if name == "alpha" else "[1/día]"
        print(f"  {name:<10} = {val:>10.4f}  {unit}")

    steady_state = compute_steady_state(transition_rates)

    print("\n── Estado Estacionario Analítico ───────────────")
    print(f"  V* (visitas activas)    = {steady_state['V_star']:>10.2f}")
    print(f"  P* (viendo producto)    = {steady_state['P_star']:>10.2f}")
    print(f"  C* (en carrito)         = {steady_state['C_star']:>10.2f}")
    print(f"  Compras/día (eq.)       = {steady_state['daily_purchases']:>10.2f}")
    print(f"  Abandonos/día (eq.)     = {steady_state['dA_dt_star']:>10.2f}")

    print("\n── Análisis de Sensibilidad ─────────────────────")
    df_sens = sensitivity_analysis(transition_rates)
    print(f"  {'Parámetro':<12} {'Elasticidad':>12}  {'Impacto +10%':>13}")
    print(f"  {'-'*12}   {'-'*12}  {'-'*13}")
    for _, row in df_sens.iterrows():
        print(f"  {row['parametro']:<12} {row['elasticidad']:>12.4f}  {row['impacto_positivo']:>12.2%}")

    return transition_rates, steady_state
