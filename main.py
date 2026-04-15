"""
main.py
-------
Orquestador Principal del Proyecto de Funnel Analytics

Ejecuta el pipeline completo en orden secuencial:
  1. Generación del dataset sintético
  2. Exploración y análisis de datos (EDA)
  3. Modelo Naive Bayes (probabilidades)
  4. Conversión probabilidades → tasas (EDO)
  5. Sistema de Ecuaciones Diferenciales
  6. Simulación de escenarios estratégicos
  7. Análisis de negocio y recomendaciones

Uso:
    python main.py
    python main.py --no-plots    # Omitir visualizaciones
    python main.py --days 60     # Cambiar horizonte de simulación

Autor: Proyecto Funnel Analytics
"""

import argparse
import sys
import time
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL
# ─────────────────────────────────────────────────────────────────────────────

DATA_PATH    = Path("data/ecommerce_sessions.csv")
OUTPUT_DIR   = Path("outputs")
DEFAULT_DAYS = 90


# ─────────────────────────────────────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────────────────────────────────────

def banner() -> None:
    """Imprime el banner inicial del proyecto."""
    print("\n")
    print("╔══════════════════════════════════════════════════════════╗")
    print("║          FUNNEL ANALYTICS — PIPELINE COMPLETO           ║")
    print("║   Datos → Probabilidades → Tasas → Dinámica → Negocio  ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


def step_header(step: int, title: str) -> None:
    """Imprime encabezado de paso numerado."""
    print(f"\n{'─'*60}")
    print(f"  PASO {step}: {title}")
    print(f"{'─'*60}")


def elapsed(start: float) -> str:
    """Formatea el tiempo transcurrido."""
    secs = time.time() - start
    return f"{secs:.1f}s"


def parse_args() -> argparse.Namespace:
    """Parsea argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Funnel Analytics – Pipeline de modelado matemático de ecommerce"
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Ejecutar sin generar gráficas (útil en entornos sin display)"
    )
    parser.add_argument(
        "--days", type=int, default=DEFAULT_DAYS,
        help=f"Número de días a simular (por defecto: {DEFAULT_DAYS})"
    )
    parser.add_argument(
        "--skip-data-gen", action="store_true",
        help="Omitir generación de datos si el CSV ya existe"
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    banner()

    t0_global = time.time()

    # ── PASO 0: Generación de datos ─────────────────────────────────
    step_header(0, "GENERACIÓN DEL DATASET SINTÉTICO")
    t0 = time.time()

    if not DATA_PATH.exists() or not args.skip_data_gen:
        from generate_dataset import generate_dataset, save_dataset
        df_raw = generate_dataset()
        save_dataset(df_raw, DATA_PATH)
    else:
        print(f"  [→] Dataset existente detectado: {DATA_PATH}")

    print(f"  ⏱  Completado en {elapsed(t0)}")

    # ── PASO 1: EDA ──────────────────────────────────────────────────
    step_header(1, "EXPLORACIÓN Y ANÁLISIS DE DATOS")
    t0 = time.time()

    from data_processing import run_eda
    df_clean, funnel_rates = run_eda(DATA_PATH)

    print(f"\n  ⏱  Completado en {elapsed(t0)}")

    # ── PASO 2: Naive Bayes ──────────────────────────────────────────
    step_header(2, "MODELO PREDICTIVO NAIVE BAYES")
    t0 = time.time()

    from naive_bayes_model import run_naive_bayes_pipeline
    models, nb_metrics, probs_full = run_naive_bayes_pipeline(df_clean)

    print(f"\n  ⏱  Completado en {elapsed(t0)}")

    # ── PASO 3: Conversión probabilidades → tasas ────────────────────
    step_header(3, "CONVERSIÓN PROBABILIDADES → TASAS EDO")
    t0 = time.time()

    from rate_conversion import run_rate_conversion
    transition_rates, steady_state = run_rate_conversion(df_clean, funnel_rates)

    print(f"\n  ⏱  Completado en {elapsed(t0)}")

    # ── PASO 4: Sistema de EDOs ──────────────────────────────────────
    step_header(4, "SISTEMA DE ECUACIONES DIFERENCIALES")
    t0 = time.time()

    from differential_model import run_differential_model
    t_array, sol_baseline, ode_metrics = run_differential_model(
        transition_rates,
        t_days=args.days
    )

    print(f"\n  ⏱  Completado en {elapsed(t0)}")

    # ── PASO 5: Simulación de escenarios ────────────────────────────
    step_header(5, "SIMULACIÓN DE ESCENARIOS ESTRATÉGICOS")
    t0 = time.time()

    from simulation import run_simulation
    results, df_comparison = run_simulation(
        transition_rates,
        save_plots=not args.no_plots,
    )

    print(f"\n  ⏱  Completado en {elapsed(t0)}")

    # ── PASO 6: Análisis de negocio ──────────────────────────────────
    step_header(6, "ANÁLISIS DE NEGOCIO Y RECOMENDACIONES")
    t0 = time.time()

    from business_analysis import run_business_analysis
    run_business_analysis(df_clean, funnel_rates, transition_rates, nb_metrics)

    print(f"\n  ⏱  Completado en {elapsed(t0)}")

    # ── RESUMEN FINAL ────────────────────────────────────────────────
    print("\n")
    print("╔══════════════════════════════════════════════════════════╗")
    print("║                  PIPELINE COMPLETADO ✓                 ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║  Sesiones analizadas : {len(df_clean):>8,}                       ║")
    print(f"║  Conversión global   : {funnel_rates['overall_cvr']:>8.2%}                       ║")
    print(f"║  Compras simuladas   : {ode_metrics['total_purchases']:>8,.0f}  ({args.days} días)         ║")
    print(f"║  Tiempo total        : {elapsed(t0_global):>8}                       ║")
    if not args.no_plots:
        print("║  Gráficos generados  : outputs/                         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


if __name__ == "__main__":
    main()
