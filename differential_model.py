"""
differential_model.py
---------------------
Módulo 4: Sistema de Ecuaciones Diferenciales Ordinarias (EDOs)

MODELO MATEMÁTICO: Funnel de Conversión como Sistema Dinámico
─────────────────────────────────────────────────────────────

Definición de variables de estado:
  V(t) : Usuarios en etapa de Visita (usuarios activos en el sitio)
  P(t) : Usuarios en etapa de Vista de Producto
  C(t) : Usuarios en etapa de Carrito
  A(t) : Acumulado de abandonos (estado absorbente)
  B(t) : Acumulado de compras (estado absorbente)

Sistema de EDOs:
  ┌──────────────────────────────────────────────────────────────────┐
  │  dV/dt = α   - (λ_VP + μ_V) · V(t)                            │
  │  dP/dt = λ_VP · V(t)  - (λ_PC + μ_P) · P(t)                  │
  │  dC/dt = λ_PC · P(t)  - (λ_CB + λ_CA) · C(t)                 │
  │  dA/dt = λ_CA · C(t)                                           │
  │  dB/dt = λ_CB · C(t)                                           │
  └──────────────────────────────────────────────────────────────────┘

Interpretación:
  - dV/dt: Visitantes entran al funnel (α), salen hacia producto (λ_VP)
           o abandonan el sitio sin acción (μ_V)
  - dP/dt: Flujo desde V, salen hacia carrito (λ_PC) o abandonan (μ_P)
  - dC/dt: Flujo desde P, se dividen en compra (λ_CB) o abandono (λ_CA)
  - A, B son estados absorbentes que acumulan trayectorias terminadas

Nota: El sistema es lineal → tiene solución analítica,
pero usamos scipy.odeint para generalizar a versiones no lineales.

Autor: Proyecto Funnel Analytics
"""

import numpy as np
from scipy.integrate import odeint, solve_ivp
from typing import Dict, List, Tuple, Callable


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1: DEFINICIÓN DEL SISTEMA DE EDOs
# ─────────────────────────────────────────────────────────────────────────────

def funnel_ode_system(
    state: List[float],
    t: float,
    alpha: float,
    lam_VP: float,
    lam_PC: float,
    lam_CB: float,
    lam_CA: float,
    mu_V: float,
    mu_P: float,
) -> List[float]:
    """
    Define el sistema de EDOs del funnel de conversión.

    Parameters
    ----------
    state : list  [V, P, C, A, B] - estado actual del sistema
    t     : float - tiempo actual (requerido por odeint, no usado directamente)
    alpha : float - tasa de entrada de visitas [visitas/día]
    lam_VP : float - tasa V → P  [1/día]
    lam_PC : float - tasa P → C  [1/día]
    lam_CB : float - tasa C → B  [1/día]
    lam_CA : float - tasa C → A  [1/día]
    mu_V   : float - tasa salida V sin producto [1/día]
    mu_P   : float - tasa salida P sin carrito  [1/día]

    Returns
    -------
    list
        Derivadas [dV/dt, dP/dt, dC/dt, dA/dt, dB/dt]
    """
    V, P, C, A, B = state

    # Garantizar no negativos (floor por seguridad numérica)
    V = max(V, 0.0)
    P = max(P, 0.0)
    C = max(C, 0.0)

    dV_dt = alpha - (lam_VP + mu_V) * V
    dP_dt = lam_VP * V - (lam_PC + mu_P) * P
    dC_dt = lam_PC * P - (lam_CB + lam_CA) * C
    dA_dt = lam_CA * C
    dB_dt = lam_CB * C

    return [dV_dt, dP_dt, dC_dt, dA_dt, dB_dt]


def funnel_ode_with_seasonality(
    state: List[float],
    t: float,
    alpha_base: float,
    lam_VP: float,
    lam_PC: float,
    lam_CB: float,
    lam_CA: float,
    mu_V: float,
    mu_P: float,
    amplitude: float = 0.2,
    period: float = 7.0,
) -> List[float]:
    """
    Variante del sistema con tráfico estacional (sinusoidal semanal).

    α(t) = α_base · (1 + A · sin(2π·t/T))

    Modela el efecto del día de la semana en el tráfico entrante.
    """
    alpha_t = alpha_base * (1 + amplitude * np.sin(2 * np.pi * t / period))
    return funnel_ode_system(state, t, alpha_t, lam_VP, lam_PC, lam_CB, lam_CA, mu_V, mu_P)


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2: SOLVER
# ─────────────────────────────────────────────────────────────────────────────

def solve_funnel_ode(
    rates: Dict[str, float],
    t_span: Tuple[float, float] = (0, 90),
    dt: float = 0.1,
    initial_conditions: Dict[str, float] = None,
    seasonal: bool = False,
    seasonal_amplitude: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resuelve el sistema de EDOs del funnel.

    Parameters
    ----------
    rates : dict
        Tasas del sistema (alpha, lam_VP, lam_PC, lam_CB, lam_CA, mu_V, mu_P)
    t_span : tuple
        (t_inicio, t_fin) en días
    dt : float
        Paso de tiempo en días
    initial_conditions : dict, optional
        {V0, P0, C0, A0, B0}. Por defecto, estado estacionario aproximado.
    seasonal : bool
        Si True, usa el modelo con estacionalidad semanal.

    Returns
    -------
    t_array : np.ndarray  Vector de tiempos
    sol     : np.ndarray  Matriz de solución [n_t, 5] (V, P, C, A, B)
    """
    # Condiciones iniciales
    if initial_conditions is None:
        # Iniciar desde estado estacionario aproximado
        from rate_conversion import compute_steady_state
        ss = compute_steady_state(rates)
        V0 = ss["V_star"]
        P0 = ss["P_star"]
        C0 = ss["C_star"]
        A0 = 0.0  # Acumulados empiezan en 0
        B0 = 0.0
    else:
        V0 = initial_conditions.get("V", 0.0)
        P0 = initial_conditions.get("P", 0.0)
        C0 = initial_conditions.get("C", 0.0)
        A0 = initial_conditions.get("A", 0.0)
        B0 = initial_conditions.get("B", 0.0)

    y0 = [V0, P0, C0, A0, B0]
    t_array = np.arange(t_span[0], t_span[1] + dt, dt)

    # Parámetros del sistema
    params = (
        rates["alpha"],
        rates["lam_VP"],
        rates["lam_PC"],
        rates["lam_CB"],
        rates["lam_CA"],
        rates["mu_V"],
        rates["mu_P"],
    )

    if seasonal:
        # Para estacionalidad usamos solve_ivp
        def ode_wrapper(t, y):
            return funnel_ode_with_seasonality(
                y, t,
                rates["alpha"],
                rates["lam_VP"],
                rates["lam_PC"],
                rates["lam_CB"],
                rates["lam_CA"],
                rates["mu_V"],
                rates["mu_P"],
                amplitude=seasonal_amplitude,
            )
        result = solve_ivp(
            ode_wrapper,
            t_span,
            y0,
            t_eval=t_array,
            method="RK45",
            rtol=1e-6,
            atol=1e-9,
        )
        sol = result.y.T  # transponer a [n_t, 5]
    else:
        sol = odeint(funnel_ode_system, y0, t_array, args=params)

    return t_array, sol


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3: SOLUCIÓN ANALÍTICA
# ─────────────────────────────────────────────────────────────────────────────

def analytical_steady_state(rates: Dict[str, float]) -> Dict[str, float]:
    """
    Calcula el estado estacionario analítico del sistema de EDOs.

    En equilibrio (dX/dt = 0):
      V* = α / (λ_VP + μ_V)
      P* = λ_VP · V* / (λ_PC + μ_P)
      C* = λ_PC · P* / (λ_CB + λ_CA)

      A y B son estados absorbentes → crecen indefinidamente.
      Tasa de compras en equilibrio: dB/dt* = λ_CB · C*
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

    return {
        "V_star":       V_star,
        "P_star":       P_star,
        "C_star":       C_star,
        "purchases_per_day": lCB * C_star,
        "abandons_per_day":  lCA * C_star,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4: MÉTRICAS DE SIMULACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def extract_simulation_metrics(
    t_array: np.ndarray,
    sol: np.ndarray,
    rates: Dict[str, float]
) -> Dict:
    """
    Extrae métricas clave de la trayectoria simulada.

    Returns
    -------
    dict con:
      - total_purchases    : B(T_final) − B(0)
      - total_abandonments : A(T_final) − A(0)
      - purchases_per_day  : media de dB/dt durante simulación
      - max_V, max_P, max_C: picos de cada estado
      - time_to_steady_state: días hasta estabilización de V
    """
    V, P, C, A, B = sol[:, 0], sol[:, 1], sol[:, 2], sol[:, 3], sol[:, 4]

    total_purchases    = B[-1] - B[0]
    total_abandonments = A[-1] - A[0]

    # Tasa de compras por día (diff de B)
    dB = np.diff(B) / np.diff(t_array)
    avg_purchases_per_day = np.mean(dB)

    # Tiempo hasta estabilización de V (|V - V*| < 5% de V*)
    ss = analytical_steady_state(rates)
    V_star = ss["V_star"]
    threshold = 0.05 * abs(V_star)
    stable_mask = np.abs(V - V_star) < threshold
    time_to_stable = t_array[stable_mask][0] if stable_mask.any() else t_array[-1]

    return {
        "total_purchases":       total_purchases,
        "total_abandonments":    total_abandonments,
        "avg_purchases_per_day": avg_purchases_per_day,
        "max_V":                 V.max(),
        "max_P":                 P.max(),
        "max_C":                 C.max(),
        "final_V":               V[-1],
        "final_P":               P[-1],
        "final_C":               C[-1],
        "time_to_steady_state":  time_to_stable,
        "V_star":                V_star,
        "C_star":                ss["C_star"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5: PIPELINE COMPLETO
# ─────────────────────────────────────────────────────────────────────────────

def run_differential_model(
    rates: Dict[str, float],
    t_days: int = 90
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Ejecuta el modelo de EDOs y reporta resultados.

    Returns
    -------
    t_array : np.ndarray
    sol     : np.ndarray   [n_t, 5]
    metrics : dict
    """
    print("\n" + "▓" * 60)
    print("  MÓDULO 4: SISTEMA DE ECUACIONES DIFERENCIALES")
    print("▓" * 60)

    print("\n── Sistema de EDOs ──────────────────────────────")
    print("  dV/dt = α - (λ_VP + μ_V) · V")
    print("  dP/dt = λ_VP·V - (λ_PC + μ_P) · P")
    print("  dC/dt = λ_PC·P - (λ_CB + λ_CA) · C")
    print("  dA/dt = λ_CA · C   [absorbente]")
    print("  dB/dt = λ_CB · C   [absorbente]")

    print("\n── Parámetros del sistema ───────────────────────")
    for k, v in rates.items():
        print(f"  {k:<10} = {v:.4f}")

    print(f"\n── Simulando {t_days} días ──────────────────────────")

    # Iniciar desde cero (arranque del sitio)
    initial = {"V": 0.0, "P": 0.0, "C": 0.0, "A": 0.0, "B": 0.0}
    t_array, sol = solve_funnel_ode(
        rates,
        t_span=(0, t_days),
        dt=0.1,
        initial_conditions=initial,
        seasonal=False,
    )

    metrics = extract_simulation_metrics(t_array, sol, rates)

    print("\n── Resultados de Simulación Baseline ───────────")
    print(f"  Periodo simulado          : {t_days} días")
    print(f"  Compras totales           : {metrics['total_purchases']:>10,.0f}")
    print(f"  Abandonos totales         : {metrics['total_abandonments']:>10,.0f}")
    print(f"  Compras/día (promedio)    : {metrics['avg_purchases_per_day']:>10.2f}")
    print(f"  Estado estacionario V*    : {metrics['V_star']:>10.2f} usuarios activos")
    print(f"  Estado estacionario C*    : {metrics['C_star']:>10.2f} en carrito")
    print(f"  Tiempo a estacionario     : {metrics['time_to_steady_state']:>10.1f} días")

    return t_array, sol, metrics
