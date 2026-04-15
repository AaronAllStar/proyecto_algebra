"""
simulation.py
-------------
Módulo 5: Simulación de Escenarios Estratégicos

Simula variaciones del sistema de EDOs bajo diferentes hipótesis de negocio:

  ESCENARIO 1 - Baseline            : Sistema con tasas reales del dataset
  ESCENARIO 2 - Mayor tráfico       : α × 1.5  (50% más visitas)
  ESCENARIO 3 - Mejor conversión    : λ_PC × 1.3, λ_CB × 1.3 (optimización UX)
  ESCENARIO 4 - Reducción abandono  : λ_CA × 0.5 (recuperación de carrito)
  ESCENARIO 5 - Campaña email       : α × 1.2 + λ_CB × 1.15 (campaña mixta)
  ESCENARIO 6 - Combinado óptimo    : Mejor de cada mundo

Análisis de ROI:
  Asume costo fijo por acción y ticket promedio para calcular ingresos estimados.

Genera visualizaciones comparativas de V(t), P(t), C(t), A(t), B(t).

Autor: Proyecto Funnel Analytics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Tuple
from pathlib import Path

from differential_model import solve_funnel_ode, extract_simulation_metrics

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE NEGOCIO
# ─────────────────────────────────────────────────────────────────────────────

TICKET_PROMEDIO     = 85.0    # USD por compra
COSTO_TRAFICO_EXTRA = 500.0   # USD/día por aumentar 50% el tráfico (paid)
COSTO_UX_MEJORA     = 200.0   # USD/día para optimización UX
COSTO_RECUP_CARRITO = 150.0   # USD/día para email de recuperación de carrito
SIMULATION_DAYS     = 90

OUTPUT_DIR = Path("outputs")


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1: DEFINICIÓN DE ESCENARIOS
# ─────────────────────────────────────────────────────────────────────────────

def define_scenarios(base_rates: Dict[str, float]) -> Dict[str, Dict]:
    """
    Define todos los escenarios de simulación con sus tasas modificadas
    y metadatos de negocio (costo, descripción, paleta de color).

    Returns
    -------
    dict
        Escenarios mapeados a {rates, description, color, daily_cost}
    """
    scenarios = {
        "Baseline": {
            "rates":       base_rates.copy(),
            "description": "Sistema actual con tasas reales del dataset",
            "color":       "#6C757D",
            "daily_cost":  0.0,
        },
        "+50% Tráfico": {
            "rates": {**base_rates, "alpha": base_rates["alpha"] * 1.50},
            "description": "Inversión en paid media → +50% de visitas",
            "color":       "#2196F3",
            "daily_cost":  COSTO_TRAFICO_EXTRA,
        },
        "+30% Conversión": {
            "rates": {
                **base_rates,
                "lam_PC": base_rates["lam_PC"] * 1.30,
                "lam_CB": base_rates["lam_CB"] * 1.30,
            },
            "description": "Optimización UX → +30% en tasas P→C y C→B",
            "color":       "#4CAF50",
            "daily_cost":  COSTO_UX_MEJORA,
        },
        "−50% Abandono": {
            "rates": {**base_rates, "lam_CA": base_rates["lam_CA"] * 0.50},
            "description": "Email de recuperación → −50% abandono de carrito",
            "color":       "#FF9800",
            "daily_cost":  COSTO_RECUP_CARRITO,
        },
        "Campaña Email": {
            "rates": {
                **base_rates,
                "alpha":   base_rates["alpha"] * 1.20,
                "lam_CB":  base_rates["lam_CB"] * 1.15,
            },
            "description": "+20% tráfico email segmentado + +15% cierre",
            "color":       "#9C27B0",
            "daily_cost":  200.0,
        },
        "Estrategia Óptima": {
            "rates": {
                **base_rates,
                "alpha":   base_rates["alpha"] * 1.20,
                "lam_PC":  base_rates["lam_PC"] * 1.20,
                "lam_CB":  base_rates["lam_CB"] * 1.25,
                "lam_CA":  base_rates["lam_CA"] * 0.60,
            },
            "description": "Combinación óptima: tráfico + conversión + recuperación",
            "color":       "#F44336",
            "daily_cost":  COSTO_TRAFICO_EXTRA * 0.4 + COSTO_UX_MEJORA + COSTO_RECUP_CARRITO,
        },
    }
    return scenarios


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2: EJECUCIÓN DE ESCENARIOS
# ─────────────────────────────────────────────────────────────────────────────

def run_all_scenarios(
    scenarios: Dict[str, Dict],
    t_days: int = SIMULATION_DAYS,
) -> Dict[str, Dict]:
    """
    Ejecuta la simulación de EDOs para todos los escenarios.

    Returns
    -------
    dict
        Mapa escenario → {t, sol, metrics}
    """
    results = {}

    for name, config in scenarios.items():
        t, sol = solve_funnel_ode(
            config["rates"],
            t_span=(0, t_days),
            dt=0.1,
            initial_conditions={"V": 0, "P": 0, "C": 0, "A": 0, "B": 0},
        )
        metrics = extract_simulation_metrics(t, sol, config["rates"])
        results[name] = {
            "t":          t,
            "sol":        sol,
            "metrics":    metrics,
            "color":      config["color"],
            "description": config["description"],
            "daily_cost": config["daily_cost"],
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3: ANÁLISIS COMPARATIVO
# ─────────────────────────────────────────────────────────────────────────────

def build_comparison_table(
    results: Dict[str, Dict],
    t_days: int = SIMULATION_DAYS,
) -> pd.DataFrame:
    """
    Construye tabla comparativa de KPIs por escenario con análisis de ROI.

    Métricas incluidas:
      - Compras totales en el periodo
      - Compras/día promedio
      - Ingresos estimados (compras × ticket promedio)
      - Costo total de la estrategia
      - ROI incremental vs. Baseline [(ingresos_extra - costo) / costo]
    """
    baseline_purchases = results["Baseline"]["metrics"]["total_purchases"]
    baseline_revenue   = baseline_purchases * TICKET_PROMEDIO

    records = []
    for name, res in results.items():
        purchases    = res["metrics"]["total_purchases"]
        abandonments = res["metrics"]["total_abandonments"]
        revenue      = purchases * TICKET_PROMEDIO
        total_cost   = res["daily_cost"] * t_days
        extra_revenue = revenue - baseline_revenue

        roi = (extra_revenue - total_cost) / total_cost if total_cost > 0 else None

        records.append({
            "Escenario":          name,
            "Compras_totales":    round(purchases),
            "Abandon_totales":    round(abandonments),
            "Compras/día":        round(res["metrics"]["avg_purchases_per_day"], 2),
            "Ingresos_USD":       round(revenue),
            "Costo_total_USD":    round(total_cost),
            "Ingr_extra_USD":     round(extra_revenue),
            "ROI":                round(roi, 2) if roi is not None else "N/A (Baseline)",
            "C*_equilibrio":      round(res["metrics"]["C_star"], 2),
        })

    df = pd.DataFrame(records).set_index("Escenario")
    return df


def print_comparison_table(df: pd.DataFrame) -> None:
    """Imprime la tabla comparativa con formato."""
    print("\n── Tabla Comparativa de Escenarios ─────────────────")
    print(df.to_string())

    # Mejor ROI
    df_numeric = df[df["ROI"] != "N/A (Baseline)"].copy()
    df_numeric["ROI"] = df_numeric["ROI"].astype(float)
    best = df_numeric["ROI"].idxmax()
    print(f"\n  🏆 Mejor ROI: '{best}' con ROI = {df_numeric.loc[best, 'ROI']:.2f}x")

    # Mayor volumen de compras
    best_vol = df["Compras_totales"].idxmax()
    print(f"  📦 Mayor volumen: '{best_vol}' con {df.loc[best_vol, 'Compras_totales']:,} compras")


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4: VISUALIZACIONES
# ─────────────────────────────────────────────────────────────────────────────

def _setup_plot_style() -> None:
    """Configura el estilo visual de matplotlib."""
    plt.rcParams.update({
        "figure.facecolor":  "#0D1117",
        "axes.facecolor":    "#161B22",
        "axes.edgecolor":    "#30363D",
        "axes.labelcolor":   "#C9D1D9",
        "xtick.color":       "#8B949E",
        "ytick.color":       "#8B949E",
        "text.color":        "#C9D1D9",
        "grid.color":        "#21262D",
        "grid.linestyle":    "--",
        "grid.alpha":        0.6,
        "legend.facecolor":  "#161B22",
        "legend.edgecolor":  "#30363D",
        "font.family":       "DejaVu Sans",
        "font.size":         10,
    })


def plot_funnel_dynamics(
    results: Dict[str, Dict],
    save_path: Path = None,
) -> None:
    """
    Gráfico 1: Dinámica del funnel por escenario (V, P, C, B).
    Muestra la evolución temporal de cada variable de estado.
    """
    _setup_plot_style()

    state_labels = ["V(t) — Visitas", "P(t) — Producto", "C(t) — Carrito", "B(t) — Compras acum."]
    state_indices = [0, 1, 2, 4]  # V, P, C, B
    colors_states = ["#58A6FF", "#56D364", "#F97316", "#FF6B6B"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "Dinámica del Funnel de Conversión — Comparativa de Escenarios",
        fontsize=15, fontweight="bold", color="#E6EDF3", y=1.01
    )
    axes = axes.flatten()

    for ax_idx, (state_idx, label, color_state) in enumerate(
        zip(state_indices, state_labels, colors_states)
    ):
        ax = axes[ax_idx]
        ax.set_title(label, fontsize=11, color="#E6EDF3", pad=8)
        ax.set_xlabel("Días", fontsize=9)
        ax.set_ylabel("Usuarios", fontsize=9)
        ax.grid(True, alpha=0.3)

        for name, res in results.items():
            t   = res["t"]
            sol = res["sol"]
            ax.plot(
                t, sol[:, state_idx],
                color=res["color"],
                label=name,
                linewidth=2.0 if name == "Baseline" else 1.5,
                linestyle="-" if name == "Baseline" else "--" if name == "Estrategia Óptima" else "-",
                alpha=0.8,
            )

        ax.legend(fontsize=7, loc="lower right", framealpha=0.7)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0D1117")
        print(f"  [✓] Gráfico guardado: {save_path}")
    plt.show()
    plt.close()


def plot_roi_comparison(
    df_comparison: pd.DataFrame,
    save_path: Path = None,
) -> None:
    """
    Gráfico 2: Comparativa de ingresos y ROI por escenario.
    Barras de ingresos + línea de ROI.
    """
    _setup_plot_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Análisis de Negocio: Ingresos y ROI por Escenario",
        fontsize=14, fontweight="bold", color="#E6EDF3"
    )

    scenarios = df_comparison.index.tolist()
    x = np.arange(len(scenarios))
    revenues = df_comparison["Ingresos_USD"].values
    costs    = df_comparison["Costo_total_USD"].values

    # ── Gráfico izquierdo: Ingresos vs Costo ────────────────────────
    colors = ["#58A6FF", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]
    bars = ax1.bar(x, revenues, color=colors[:len(scenarios)], alpha=0.85, width=0.6, label="Ingresos")
    ax1.bar(x, costs, color="#F44336", alpha=0.5, width=0.6, label="Costo estrategia", bottom=0)
    ax1.set_title("Ingresos estimados (90 días)", color="#E6EDF3", fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("USD", fontsize=9)
    ax1.legend(fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    # Anotar valores
    for bar, val in zip(bars, revenues):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + revenues.max() * 0.01,
            f"${val:,.0f}", ha="center", va="bottom", fontsize=7, color="#E6EDF3"
        )

    # ── Gráfico derecho: Compras diarias ────────────────────────────
    daily = df_comparison["Compras/día"].values
    bars2 = ax2.bar(x, daily, color=colors[:len(scenarios)], alpha=0.85, width=0.6)
    ax2.set_title("Compras promedio por día", color="#E6EDF3", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("Compras/día", fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)

    baseline_daily = df_comparison.loc["Baseline", "Compras/día"]
    ax2.axhline(baseline_daily, color="#6C757D", linestyle="--", alpha=0.6, label="Baseline")
    ax2.legend(fontsize=9)

    for bar, val in zip(bars2, daily):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + daily.max() * 0.01,
            f"{val:.1f}", ha="center", va="bottom", fontsize=8, color="#E6EDF3"
        )

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0D1117")
        print(f"  [✓] Gráfico guardado: {save_path}")
    plt.show()
    plt.close()


def plot_abandonment_vs_purchases(
    results: Dict[str, Dict],
    save_path: Path = None,
) -> None:
    """
    Gráfico 3: Scatter abandono vs compras por escenario.
    Muestra el trade-off entre pérdida y ganancia.
    """
    _setup_plot_style()

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_title(
        "Compras vs. Abandonos por Escenario (90 días)",
        fontsize=13, color="#E6EDF3", pad=12
    )

    for name, res in results.items():
        purchases    = res["metrics"]["total_purchases"]
        abandonments = res["metrics"]["total_abandonments"]
        ax.scatter(
            abandonments, purchases,
            color=res["color"],
            s=180, zorder=5, alpha=0.9, edgecolors="white", linewidths=0.8
        )
        ax.annotate(
            name,
            (abandonments, purchases),
            textcoords="offset points",
            xytext=(10, 5),
            fontsize=8, color=res["color"]
        )

    ax.set_xlabel("Abandonos totales", fontsize=10)
    ax.set_ylabel("Compras totales", fontsize=10)
    ax.grid(True, alpha=0.3)

    # Línea de tendencia ideal (más compras, menos abandonos = esquina superior izquierda)
    ax.annotate(
        "← Ideal: menos abandonos,\n   más compras →",
        xy=(0.05, 0.92), xycoords="axes fraction",
        fontsize=9, color="#56D364",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#21262D", alpha=0.8)
    )

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0D1117")
        print(f"  [✓] Gráfico guardado: {save_path}")
    plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5: PIPELINE COMPLETO
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation(
    base_rates: Dict[str, float],
    save_plots: bool = True,
) -> Tuple[Dict[str, Dict], pd.DataFrame]:
    """
    Pipeline completo de simulación de escenarios.

    Returns
    -------
    results       : dict   Resultados por escenario
    df_comparison : DataFrame  Tabla comparativa KPIs
    """
    print("\n" + "▓" * 60)
    print("  MÓDULO 5: SIMULACIÓN DE ESCENARIOS ESTRATÉGICOS")
    print("▓" * 60)

    # Definir y ejecutar escenarios
    scenarios = define_scenarios(base_rates)
    print(f"\n  Escenarios configurados: {len(scenarios)}")
    for name, cfg in scenarios.items():
        print(f"    • {name:<22} — {cfg['description']}")

    print(f"\n  Simulando {SIMULATION_DAYS} días por escenario...")
    results = run_all_scenarios(scenarios, t_days=SIMULATION_DAYS)
    print("  [✓] Simulación completada.")

    # Comparativa
    df_comparison = build_comparison_table(results, t_days=SIMULATION_DAYS)
    print_comparison_table(df_comparison)

    # Visualizaciones
    if save_plots:
        print("\n── Generando visualizaciones ─────────────────────")
        plot_funnel_dynamics(results, save_path=OUTPUT_DIR / "funnel_dynamics.png")
        plot_roi_comparison(df_comparison, save_path=OUTPUT_DIR / "roi_comparison.png")
        plot_abandonment_vs_purchases(results, save_path=OUTPUT_DIR / "abandonment_vs_purchases.png")

    return results, df_comparison
