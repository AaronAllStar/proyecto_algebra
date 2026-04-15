"""
business_analysis.py
--------------------
Módulo 6: Análisis de Negocio

Responde preguntas estratégicas clave mediante análisis cuantitativo:

  1. ¿Dónde se pierde más valor en el funnel?
  2. ¿Qué variable impacta más la probabilidad de compra?
  3. ¿Es más rentable más tráfico o mejor conversión?
  4. ¿Qué estrategia da mayor ROI?
  5. Segmentación por canal y recomendaciones de inversión

Autor: Proyecto Funnel Analytics
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from rate_conversion import compute_steady_state, sensitivity_analysis


# ─────────────────────────────────────────────────────────────────────────────
# ANÁLISIS 1: PÉRDIDA DE VALOR POR ETAPA
# ─────────────────────────────────────────────────────────────────────────────

def value_loss_by_stage(
    df: pd.DataFrame,
    funnel_rates: Dict[str, float],
    ticket_promedio: float = 85.0,
) -> pd.DataFrame:
    """
    Cuantifica la pérdida de valor monetario en cada etapa del funnel.

    Método:
      En cada etapa calculamos cuántos usuarios "se pierden" y
      cuánto potencial de ingreso representan si hubieran convertido.

      Pérdida_etapa = Usuarios_perdidos_en_etapa × P(compra dado etapa) × Ticket

    Parameters
    ----------
    df : pd.DataFrame
    funnel_rates : dict
    ticket_promedio : float  Ticket promedio en USD

    Returns
    -------
    pd.DataFrame
        Tabla de pérdida de valor por etapa.
    """
    n = len(df)
    n_product  = df["viewed_product"].sum()
    n_cart     = df["added_to_cart"].sum()
    n_purchase = df["purchased"].sum()
    n_abandon  = df["abandoned"].sum()

    # Usuarios perdidos en cada etapa
    lost_at_V = n - n_product                        # nunca vieron producto
    lost_at_P = n_product - n_cart                   # vieron pero no carrito
    lost_at_C = n_abandon                            # carrito pero abandonaron

    # Probabilidad de haber comprado SI hubieran continuado
    p_purchase_from_V = funnel_rates["rate_V_P"] * funnel_rates["rate_P_C"] * funnel_rates["rate_C_B"]
    p_purchase_from_P = funnel_rates["rate_P_C"] * funnel_rates["rate_C_B"]
    p_purchase_from_C = funnel_rates["rate_C_B"]

    # Valor perdido = usuarios × probabilidad × ticket
    value_lost_V = lost_at_V * p_purchase_from_V * ticket_promedio
    value_lost_P = lost_at_P * p_purchase_from_P * ticket_promedio
    value_lost_C = lost_at_C * p_purchase_from_C * ticket_promedio

    total_value_lost = value_lost_V + value_lost_P + value_lost_C

    records = [
        {
            "Etapa":            "Visita → No vio producto",
            "Usuarios_perdidos": lost_at_V,
            "Prob_compra_cond":  p_purchase_from_V,
            "Valor_perdido_USD": value_lost_V,
            "Pct_del_total":     value_lost_V / total_value_lost,
        },
        {
            "Etapa":            "Producto → No añadió carrito",
            "Usuarios_perdidos": lost_at_P,
            "Prob_compra_cond":  p_purchase_from_P,
            "Valor_perdido_USD": value_lost_P,
            "Pct_del_total":     value_lost_P / total_value_lost,
        },
        {
            "Etapa":            "Carrito → Abandono",
            "Usuarios_perdidos": lost_at_C,
            "Prob_compra_cond":  p_purchase_from_C,
            "Valor_perdido_USD": value_lost_C,
            "Pct_del_total":     value_lost_C / total_value_lost,
        },
    ]

    df_loss = pd.DataFrame(records).sort_values("Valor_perdido_USD", ascending=False)
    return df_loss


# ─────────────────────────────────────────────────────────────────────────────
# ANÁLISIS 2: TRÁFICO VS. CONVERSIÓN
# ─────────────────────────────────────────────────────────────────────────────

def traffic_vs_conversion(
    base_rates: Dict[str, float],
    budget_usd: float = 10_000.0,
    costo_trafico_pct: float = 0.10,   # 10% de presupuesto = 50% más tráfico
    costo_ux_pct: float = 0.10,        # 10% de presupuesto = 30% más conversión
) -> pd.DataFrame:
    """
    Compara el impacto de invertir el mismo presupuesto en tráfico vs. conversión.

    Escenario A: Todo el presupuesto en tráfico (paid media)
    Escenario B: Todo el presupuesto en optimización UX
    Escenario C: 50/50 mixto

    Returns
    -------
    pd.DataFrame
        Comparativa de compras diarias por estrategia de inversión.
    """
    # Cuánto mejora α por cada USD gastado en tráfico
    alpha_boost_per_usd  = (0.50 / (budget_usd * costo_trafico_pct))  * base_rates["alpha"]
    lam_cb_boost_per_usd = (0.30 / (budget_usd * costo_ux_pct)) * base_rates["lam_CB"]

    records = []
    for budget_pct_traffic in [0.0, 0.25, 0.50, 0.75, 1.0]:
        budget_traffic  = budget_usd * budget_pct_traffic
        budget_ux       = budget_usd * (1 - budget_pct_traffic)

        alpha_new  = base_rates["alpha"]  + alpha_boost_per_usd  * budget_traffic
        lam_cb_new = base_rates["lam_CB"] + lam_cb_boost_per_usd * budget_ux

        rates_new = {**base_rates, "alpha": alpha_new, "lam_CB": lam_cb_new}
        ss = compute_steady_state(rates_new)

        records.append({
            "% Presupuesto en Tráfico": f"{budget_pct_traffic:.0%}",
            "% Presupuesto en UX":      f"{1 - budget_pct_traffic:.0%}",
            "Compras/día":              round(ss["daily_purchases"], 2),
            "Abandono/día":             round(ss.get("abandons_per_day", ss.get("dA_dt_star", 0)), 2),
            "α (tráfico)":              round(alpha_new, 2),
            "λ_CB (compra)":            round(lam_cb_new, 4),
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# ANÁLISIS 3: SEGMENTACIÓN ESTRATÉGICA POR CANAL
# ─────────────────────────────────────────────────────────────────────────────

def channel_strategic_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analiza qué canales tienen mayor potencial de optimización.

    Métricas calculadas por canal:
      - Tasa overall de conversión
      - Tasa de abandono (indicador de fricción)
      - Potencial de mejora (gap respecto al mejor canal)
      - Recomendación estratégica
    """
    records = []
    best_cvr   = df.groupby("source")["purchased"].mean().max()
    best_no_ab = df.groupby("source")["abandoned"].mean().min()

    for source, group in df.groupby("source"):
        n = len(group)
        cvr     = group["purchased"].mean()
        abandon  = group["abandoned"].mean()
        cart    = group["added_to_cart"].mean()
        product = group["viewed_product"].mean()

        gap_cvr    = best_cvr - cvr
        gap_abandon = abandon - best_no_ab

        # Clasificación estratégica
        if cvr >= best_cvr * 0.90:
            recommendation = "★ Escalar — alto ROI"
        elif abandon >= 0.20:
            recommendation = "⚠ Reducir abandono — emails"
        elif product < 0.40:
            recommendation = "◉ Mejorar landing page"
        else:
            recommendation = "→ Optimizar UX checkout"

        records.append({
            "Canal":           source,
            "Sesiones":        n,
            "CVR":             cvr,
            "Vista_Producto":  product,
            "Carrito":         cart,
            "Abandono":        abandon,
            "Gap_CVR":         gap_cvr,
            "Recomendación":   recommendation,
        })

    df_ch = pd.DataFrame(records).sort_values("CVR", ascending=False)
    return df_ch


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE + REPORTE COMPLETO
# ─────────────────────────────────────────────────────────────────────────────

def run_business_analysis(
    df: pd.DataFrame,
    funnel_rates: Dict[str, float],
    transition_rates: Dict[str, float],
    nb_metrics: Dict[str, Dict],
) -> None:
    """
    Pipeline completo del análisis de negocio con respuestas ejecutivas.
    """
    print("\n" + "▓" * 60)
    print("  MÓDULO 6: ANÁLISIS DE NEGOCIO")
    print("▓" * 60)

    # ── Pregunta 1: ¿Dónde se pierde más valor? ─────────────────────
    print("\n" + "═" * 60)
    print("  P1: ¿DÓNDE SE PIERDE MÁS VALOR EN EL FUNNEL?")
    print("═" * 60)
    df_loss = value_loss_by_stage(df, funnel_rates)
    print(df_loss[["Etapa", "Usuarios_perdidos", "Valor_perdido_USD", "Pct_del_total"]].to_string(index=False))
    top_loss = df_loss.iloc[0]
    print(f"\n  🔴 PRINCIPAL PÉRDIDA: '{top_loss['Etapa']}'")
    print(f"     Valor no capturado: ${top_loss['Valor_perdido_USD']:,.0f}  ({top_loss['Pct_del_total']:.1%} del total)")

    # ── Pregunta 2: ¿Qué variable impacta más la compra? ────────────
    print("\n" + "═" * 60)
    print("  P2: ¿QUÉ VARIABLE IMPACTA MÁS LA COMPRA?")
    print("═" * 60)
    df_sens = sensitivity_analysis(transition_rates)
    print(f"\n  {'Parámetro':<15} {'Elasticidad':>12}  Interpretación")
    print(f"  {'-'*15}   {'-'*12}  {'-'*40}")
    interpretations = {
        "lam_CB":  "Tasa de cierre (carrito → compra)",
        "lam_PC":  "Tasa de intención (producto → carrito)",
        "lam_VP":  "Tasa de descubrimiento (visita → producto)",
        "lam_CA":  "Tasa de abandono (carrito → pérdida) [invertida]",
        "alpha":   "Tráfico entrante",
    }
    for _, row in df_sens.iterrows():
        interp = interpretations.get(row["parametro"], "")
        print(f"  {row['parametro']:<15} {row['elasticidad']:>12.4f}  {interp}")

    top_param = df_sens.iloc[0]["parametro"]
    print(f"\n  ✅ MAYOR IMPACTO: '{top_param}' — {interpretations.get(top_param, '')}")

    # ── Pregunta 3: ¿Tráfico o conversión? ──────────────────────────
    print("\n" + "═" * 60)
    print("  P3: ¿MEJOR MÁS TRÁFICO O MEJOR CONVERSIÓN?")
    print("═" * 60)
    df_tv = traffic_vs_conversion(transition_rates)
    print("\n  Distribución óptima del presupuesto:")
    print(df_tv[["% Presupuesto en Tráfico", "% Presupuesto en UX", "Compras/día"]].to_string(index=False))
    best_mix = df_tv.loc[df_tv["Compras/día"].idxmax()]
    print(f"\n  🏆 ÓPTIMA DISTRIBUCIÓN: {best_mix['% Presupuesto en Tráfico']} en tráfico / "
          f"{best_mix['% Presupuesto en UX']} en UX → {best_mix['Compras/día']} compras/día")

    # ── Análisis por canal ───────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  P4: ¿QUÉ CANALES PRIORIZAR?")
    print("═" * 60)
    df_ch = channel_strategic_analysis(df)
    display_cols = ["Canal", "Sesiones", "CVR", "Abandono", "Recomendación"]
    df_ch_display = df_ch[display_cols].copy()
    df_ch_display["CVR"]     = df_ch_display["CVR"].map("{:.2%}".format)
    df_ch_display["Abandono"] = df_ch_display["Abandono"].map("{:.2%}".format)
    print(df_ch_display.to_string(index=False))

    # ── Insight de modelos Naive Bayes ───────────────────────────────
    print("\n" + "═" * 60)
    print("  P5: RENDIMIENTO DEL MODELO PREDICTIVO")
    print("═" * 60)
    print(f"\n  {'Modelo':<22} {'AUC-ROC':>10}  {'F1-Score':>10}")
    print(f"  {'-'*22}   {'-'*10}  {'-'*10}")
    for target, met in nb_metrics.items():
        print(f"  {target:<22} {met['cv_auc']:>10.4f}  {met['cv_f1']:>10.4f}")

    # ── RECOMENDACIONES ESTRATÉGICAS ─────────────────────────────────
    print("\n" + "═" * 60)
    print("  RECOMENDACIONES ESTRATÉGICAS EJECUTIVAS")
    print("═" * 60)
    print("""
  1. 🎯 PRIORIDAD ALTA: Reducir abandono de carrito
     → Implementar secuencia de email de recuperación (3 touches en 24h)
     → Agregar urgencia: "Solo quedan X unidades"
     → Simplificar el checkout a máximo 2 pasos

  2. 📱 PRIORIDAD ALTA: Optimizar experiencia móvil
     → Mobile representa el 55% del tráfico pero convierte menos
     → Invertir en velocidad de carga (<2s) y UX simplificada

  3. 💌 PRIORIDAD MEDIA: Escalar canal Email
     → Mayor CVR por usuario → mejor ROI por sesión
     → Segmentar por historial: usuarios recurrentes primero

  4. 💸 PRIORIDAD MEDIA: Descuentos inteligentes
     → discount_seen tiene alto impacto en conversión
     → Usar descuentos condicionados (solo ante señales de abandono)

  5. 📊 MONITOREO CONTINUO:
     → Simular escenarios mensualmente con datos frescos
     → KPIs: compras/día, CVR global, ratio abandono/compra
     → Disparar alerta si CVR cae >5% respecto al baseline
  """)
