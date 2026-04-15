"""
synthetic_dataset_generator.py
================================
Generador de Dataset Sintético: Funnel de Conversión Ecommerce
--------------------------------------------------------------

Produce un archivo  synthetic_ecommerce_funnel.csv  con 120,000 sesiones
que simulan comportamiento REAL de usuarios en un ecommerce.

Filosofía de diseño
-------------------
  - Las probabilidades NO son aleatorias puras: dependen de features.
  - Cada etapa del funnel es condicional a la anterior (dependencia causal).
  - Las señales estadísticas son suficientemente fuertes para alimentar:
      · Naive Bayes
      · Modelos de conversión (logísticos, árboles)
      · Simulación con EDOs

Autor : Proyecto Funnel Analytics
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date, timedelta

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL
# ─────────────────────────────────────────────────────────────────────────────

SEED             = 2024
N_SESSIONS       = 120_000          # Total de filas del dataset
N_UNIQUE_USERS   = 75_000           # Usuarios únicos (hay recurrentes)
DATE_START       = date(2024, 1, 1)
DATE_END         = date(2024, 12, 31)
OUTPUT_PATH      = Path("data/synthetic_ecommerce_funnel.csv")


# ═════════════════════════════════════════════════════════════════════════════
# PARTE 1: VARIABLES CONTEXTUALES (independientes del funnel)
# ═════════════════════════════════════════════════════════════════════════════

def generate_session_ids(n: int) -> np.ndarray:
    """IDs únicos de sesión con prefijo legible."""
    return np.array([f"S{str(i).zfill(7)}" for i in range(1, n + 1)])


def generate_user_ids(n: int, n_users: int, rng: np.random.Generator) -> np.ndarray:
    """
    Genera user_ids tal que existan usuarios con múltiples sesiones
    (usuarios recurrentes tendrán IDs repetidos en distintas sesiones).
    """
    return np.array([f"U{str(uid).zfill(6)}" for uid in rng.integers(1, n_users + 1, size=n)])


def generate_dates(n: int, rng: np.random.Generator) -> pd.Series:
    """
    Genera fechas con distribución no uniforme:
    - Picos en temporada alta: Black Friday (nov), Navidad (dic),
      San Valentín (feb), Día de la Madre (may).
    - Fin de semana tiene más tráfico (+20%).
    """
    total_days = (DATE_END - DATE_START).days + 1
    day_offsets = np.arange(total_days)

    # Peso base por mes (temporalidad)
    month_weights = {
        1: 0.07, 2: 0.09, 3: 0.07, 4: 0.07, 5: 0.09,
        6: 0.07, 7: 0.07, 8: 0.07, 9: 0.08, 10: 0.08,
        11: 0.12, 12: 0.12
    }

    date_range = [DATE_START + timedelta(days=int(d)) for d in day_offsets]
    day_weight  = np.array([month_weights[d.month] / 30 for d in date_range])

    # Fin de semana +20%
    weekend_boost = np.array([1.2 if d.weekday() >= 5 else 1.0 for d in date_range])
    day_weight *= weekend_boost
    day_weight /= day_weight.sum()  # normalizar

    sampled_offsets = rng.choice(day_offsets, size=n, p=day_weight, replace=True)
    dates = [DATE_START + timedelta(days=int(off)) for off in sampled_offsets]
    return pd.Series(dates)


def generate_source(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Distribución realista de canales:
    organic 35% | paid_ads 25% | social 15% | direct 10% | email 10% | referral 5%
    """
    channels = ["organic", "paid_ads", "social", "direct", "email", "referral"]
    weights  = [0.35,       0.25,       0.15,     0.10,     0.10,     0.05]
    return rng.choice(channels, size=n, p=weights)


def generate_device(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    mobile 60% | desktop 30% | tablet 10%
    """
    devices = ["mobile", "desktop", "tablet"]
    weights = [0.60,     0.30,      0.10]
    return rng.choice(devices, size=n, p=weights)


def generate_campaign_type(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Tipo de campaña de marketing activa en la sesión.
    retargeting 25% | awareness 35% | seasonal_sale 20% | influencer 20%
    """
    types   = ["retargeting", "awareness", "seasonal_sale", "influencer"]
    weights = [0.25,           0.35,        0.20,            0.20]
    return rng.choice(types, size=n, p=weights)


def generate_session_time(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Tiempo de sesión en segundos con distribución log-normal sesgada.
    La mayoría de sesiones son cortas (30-120s), con cola de sesiones largas.
    Rango: 10s – 1800s
    """
    # Log-normal: mu y sigma en escala log
    mu_log    = np.log(150)   # mediana ≈ 150 segundos
    sigma_log = 0.85          # alto sesgo → cola derecha real
    raw = rng.lognormal(mean=mu_log, sigma=sigma_log, size=n)
    return np.clip(raw, 10, 1800).astype(int)


def generate_pages_viewed(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Páginas vistas por sesión.
    Distribución Poisson con lambda=4, mínimo 1, máximo 25.
    """
    raw = rng.poisson(lam=4.5, size=n)
    return np.clip(raw, 1, 25).astype(int)


def generate_returning_user(n: int, rng: np.random.Generator) -> np.ndarray:
    """30-40% usuarios recurrentes (p=0.35)."""
    return rng.binomial(1, p=0.35, size=n)


def generate_discount_seen(n: int, rng: np.random.Generator) -> np.ndarray:
    """25-35% vieron algún descuento durante la sesión (p=0.30)."""
    return rng.binomial(1, p=0.30, size=n)


# ═════════════════════════════════════════════════════════════════════════════
# PARTE 2: PROBABILIDADES CONDICIONALES DEL FUNNEL
# ═════════════════════════════════════════════════════════════════════════════

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Función sigmoide para mapear scores lineales a probabilidades [0,1]."""
    return 1.0 / (1.0 + np.exp(-x))


def compute_prob_viewed_product(df: pd.DataFrame) -> np.ndarray:
    """
    P(viewed_product = 1 | X)

    Factores que aumentan la probabilidad:
      - pages_viewed alto: usuario explorador → más exposición a productos
      - session_time largo: mayor engagement
      - source email/paid_ads: alta intención de compra
      - returning_user: ya conoce el catálogo
      - día laboral (weekday 0-4): tráfico de mayor calidad media

    Logit base ≈ 0.6 → P ≈ 0.65 en escenario neutro
    Rango esperado: 60-70%
    """
    # Score lineal (logit)
    score = np.full(len(df), 0.50)   # intercepto → P≈0.62 en neutral

    # pages_viewed: cada página extra sube el score (hasta saturar)
    score += np.clip((df["pages_viewed"] - 3) * 0.12, -0.30, 0.60)

    # session_time (normalizado a escala manejable)
    log_time = np.log1p(df["session_time"])   # log(1+t) reduce la escala
    score += (log_time - 5.0) * 0.15          # ponderación moderada

    # Efecto del canal de tráfico
    source_map = {
        "email":    +0.60,   # máxima intención
        "paid_ads": +0.35,
        "direct":   +0.20,
        "organic":  +0.05,
        "referral": -0.05,
        "social":   -0.20,   # navegación pasiva
    }
    score += df["source"].map(source_map).fillna(0.0).values

    # Usuario recurrente ya conoce el catálogo
    score += df["returning_user"].values * 0.25

    # Descuento visible puede atraer al producto
    score += df["discount_seen"].values * 0.15

    # Día de semana: weekend leve boost (curiosidad)
    score += (df["weekday"].isin([5, 6])).astype(int).values * 0.10

    return np.clip(_sigmoid(score), 0.05, 0.95)


def compute_prob_added_to_cart(df: pd.DataFrame) -> np.ndarray:
    """
    P(added_to_cart = 1 | viewed_product = 1, X)

    Solo se computa para quienes vieron producto.

    Factores clave:
      - discount_seen: efecto de urgencia / ahorro
      - returning_user: ya confía en la marca
      - device: desktop facilita agregar (pantalla grande)
      - campaign_type retargeting: usuario ya conocía el producto
      - session_time: si lleva mucho tiempo viendo → alta intención

    Rango esperado: 25-40% de los que vieron producto
    """
    score = np.full(len(df), -1.40)   # intercepto conservador → P≈0.20 en neutro

    # Descuento: impacto alto en decisión de carrito
    score += df["discount_seen"].values * 0.80

    # Recurrente: menor fricción
    score += df["returning_user"].values * 0.50

    # Dispositivo
    device_map = {"desktop": +0.40, "tablet": +0.10, "mobile": -0.30}
    score += df["device"].map(device_map).fillna(0.0).values

    # Tipo de campaña
    campaign_map = {
        "retargeting":   +0.55,   # ya consideró comprar
        "seasonal_sale": +0.35,   # urgencia de oferta
        "influencer":    +0.10,
        "awareness":     -0.10,   # top-of-funnel
    }
    score += df["campaign_type"].map(campaign_map).fillna(0.0).values

    # Tiempo en sesión (usuarios que pasan más tiempo evalúan más)
    log_time = np.log1p(df["session_time"])
    score += (log_time - 5.0) * 0.12

    # Páginas vistas: más contexto → más intención
    score += np.clip((df["pages_viewed"] - 3) * 0.08, -0.20, 0.40)

    return np.clip(_sigmoid(score), 0.03, 0.92)


def compute_prob_purchased(df: pd.DataFrame) -> np.ndarray:
    """
    P(purchased = 1 | added_to_cart = 1, X)

    Solo se computa para quienes tienen carrito activo.

    Factores clave:
      - device desktop: checkout más fácil → mayor conversión
      - discount_seen: descuento visible en checkout → cierra la venta
      - returning_user: ya tiene datos guardados, menor fricción
      - campaign retargeting: usuario altamente cualificado

    Rango esperado: 10-20% de los que agregaron carrito
    """
    score = np.full(len(df), -2.80)   # intercepto bajo → P≈0.06 en neutro

    # Dispositivo: desktop convierte significativamente más
    device_map = {"desktop": +1.00, "tablet": +0.20, "mobile": -0.60}
    score += df["device"].map(device_map).fillna(0.0).values

    # Descuento en checkout: efecto de cierre de venta
    score += df["discount_seen"].values * 0.90

    # Recurrente: datos guardados, confianza establecida
    score += df["returning_user"].values * 0.70

    # Retargeting: usuario ya investigó y regresa a comprar
    campaign_map = {
        "retargeting":   +0.80,
        "seasonal_sale": +0.50,
        "influencer":    +0.15,
        "awareness":     -0.20,
    }
    score += df["campaign_type"].map(campaign_map).fillna(0.0).values

    # Canal: email lleva usuarios de alta intención
    source_map = {
        "email":    +0.60,
        "paid_ads": +0.25,
        "direct":   +0.20,
        "organic":  +0.00,
        "referral": -0.05,
        "social":   -0.25,
    }
    score += df["source"].map(source_map).fillna(0.0).values

    # Sesión larga → más deliberación → cierre
    log_time = np.log1p(df["session_time"])
    score += (log_time - 5.0) * 0.10

    return np.clip(_sigmoid(score), 0.02, 0.90)


def compute_prob_abandoned(df: pd.DataFrame) -> np.ndarray:
    """
    P(abandoned = 1 | added_to_cart = 1, purchased = 0, X)

    abandoned = 1 SOLO si added_to_cart=1 y purchased=0.
    Dentro de ese subconjunto, modela qué tan probable es que
    el registro sea clasificado como abandono confirmado (vs. sesión activa).

    Por definición lógica:
        abandoned = (added_to_cart == 1) AND (purchased == 0)

    Este campo es DETERMINÍSTICO en este dataset.
    No hay probabilidad: si cart=1 y purchase=0 → abandoned=1.
    """
    # Se calcula de forma determinista en el pipeline principal
    pass


# ═════════════════════════════════════════════════════════════════════════════
# PARTE 3: PIPELINE DE GENERACIÓN PASO A PASO
# ═════════════════════════════════════════════════════════════════════════════

def generate_context_variables(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    PASO 1: Genera todas las variables contextuales (independientes del funnel).
    Estas variables serán los features explicativos del modelo.
    """
    print("  [1/5] Generando variables contextuales...")

    session_ids = generate_session_ids(n)
    user_ids    = generate_user_ids(n, N_UNIQUE_USERS, rng)
    dates       = generate_dates(n, rng)
    weekdays    = dates.apply(lambda d: d.weekday())   # 0=Lun … 6=Dom

    df = pd.DataFrame({
        "session_id":    session_ids,
        "user_id":       user_ids,
        "session_date":  dates.values,
        "weekday":       weekdays.values,
        "source":        generate_source(n, rng),
        "device":        generate_device(n, rng),
        "campaign_type": generate_campaign_type(n, rng),
        "session_time":  generate_session_time(n, rng),
        "pages_viewed":  generate_pages_viewed(n, rng),
        "returning_user": generate_returning_user(n, rng),
        "discount_seen":  generate_discount_seen(n, rng),
    })

    print(f"     Variables contextuales: {df.shape[1]} columnas, {len(df):,} filas")
    return df


def generate_funnel_events(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    PASO 2: Genera los eventos del funnel de forma secuencial y condicional.

    Cadena causal:
        Visita → [viewed_product] → [added_to_cart] → [purchased] / [abandoned]

    Cada etapa depende de la anterior y de las variables contextuales.
    """
    print("  [2/5] Generando eventos del funnel (probabilidades condicionales)...")
    df = df.copy()
    n  = len(df)

    # ── Etapa 1: viewed_product ─────────────────────────────────────────────
    p_view  = compute_prob_viewed_product(df)
    df["viewed_product"] = rng.binomial(1, p_view).astype(np.int8)

    # ── Etapa 2: added_to_cart (solo si vio producto) ───────────────────────
    mask_viewed  = df["viewed_product"] == 1
    p_cart       = np.zeros(n)
    p_cart[mask_viewed] = compute_prob_added_to_cart(df[mask_viewed])
    df["added_to_cart"] = np.where(
        mask_viewed,
        rng.binomial(1, p_cart),
        0
    ).astype(np.int8)

    # ── Etapa 3: purchased (solo si tiene carrito) ──────────────────────────
    mask_cart  = df["added_to_cart"] == 1
    p_purchase = np.zeros(n)
    p_purchase[mask_cart] = compute_prob_purchased(df[mask_cart])
    df["purchased"] = np.where(
        mask_cart,
        rng.binomial(1, p_purchase),
        0
    ).astype(np.int8)

    # ── Etapa 4: abandoned (determinístico) ─────────────────────────────────
    # abandoned = 1  ↔  añadió al carrito  Y  no compró
    df["abandoned"] = ((df["added_to_cart"] == 1) & (df["purchased"] == 0)).astype(np.int8)

    print(f"     Funnel generado.")
    return df


def enforce_logical_constraints(df: pd.DataFrame) -> pd.DataFrame:
    """
    PASO 3: Verifica y corrige restricciones lógicas del funnel.

    Invariantes:
        added_to_cart  ≤  viewed_product
        purchased      ≤  added_to_cart
        abandoned = 1  →  added_to_cart=1 AND purchased=0
        purchased = 1  →  abandoned=0
    """
    print("  [3/5] Verificando restricciones lógicas...")
    df = df.copy()
    violations = 0

    # Regla 1: Si añadió carrito, debe haber visto producto
    bad1 = (df["added_to_cart"] == 1) & (df["viewed_product"] == 0)
    if bad1.sum() > 0:
        df.loc[bad1, "viewed_product"] = 1
        violations += bad1.sum()

    # Regla 2: Si compró, debe tener carrito
    bad2 = (df["purchased"] == 1) & (df["added_to_cart"] == 0)
    if bad2.sum() > 0:
        df.loc[bad2, "added_to_cart"] = 1
        df.loc[bad2, "viewed_product"] = 1
        violations += bad2.sum()

    # Regla 3: Si compró, no puede abandonar
    bad3 = (df["purchased"] == 1) & (df["abandoned"] == 1)
    if bad3.sum() > 0:
        df.loc[bad3, "abandoned"] = 0
        violations += bad3.sum()

    # Regla 4: Recalcular abandoned de forma determinista
    df["abandoned"] = ((df["added_to_cart"] == 1) & (df["purchased"] == 0)).astype(np.int8)

    print(f"     Correcciones aplicadas: {violations} violaciones corregidas")
    return df


def add_returning_user_coherence(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    PASO 4: Hace coherente el campo returning_user con el user_id.

    Un usuario que aparece más de una vez en el dataset debe ser marcado
    como returning_user=1 a partir de su segunda sesión.
    """
    print("  [4/5] Aplicando coherencia de usuarios recurrentes...")
    df = df.copy()

    # Ordenar por fecha para determinar primera sesión
    df_sorted = df.sort_values(["user_id", "session_date"]).copy()

    # Marcar sesiones que no son la primera del usuario
    df_sorted["_session_rank"] = df_sorted.groupby("user_id").cumcount()
    is_returning = df_sorted["_session_rank"] >= 1
    df_sorted.loc[is_returning, "returning_user"] = 1
    df_sorted.loc[~is_returning, "returning_user"] = 0
    df_sorted.drop(columns=["_session_rank"], inplace=True)

    # Restaurar índice original
    df_sorted = df_sorted.sort_index()
    return df_sorted


def finalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    PASO 5: Ordena columnas, ajusta tipos y formatea el dataset final.
    """
    print("  [5/5] Finalizando columnas y tipos de datos...")

    column_order = [
        "session_id", "user_id", "session_date",
        "source", "device", "campaign_type",
        "session_time", "pages_viewed", "weekday",
        "returning_user", "discount_seen",
        "viewed_product", "added_to_cart", "purchased", "abandoned",
    ]

    df = df[column_order].copy()

    # Tipos de datos óptimos
    df["session_date"]  = pd.to_datetime(df["session_date"])
    df["session_time"]  = df["session_time"].astype(np.int32)
    df["pages_viewed"]  = df["pages_viewed"].astype(np.int16)
    df["weekday"]       = df["weekday"].astype(np.int8)

    for col in ["returning_user", "discount_seen", "viewed_product",
                "added_to_cart", "purchased", "abandoned"]:
        df[col] = df[col].astype(np.int8)

    return df


# ═════════════════════════════════════════════════════════════════════════════
# PARTE 4: VALIDACIONES Y REPORTE
# ═════════════════════════════════════════════════════════════════════════════

def validate_and_report(df: pd.DataFrame) -> None:
    """
    Ejecuta validaciones lógicas y muestra estadísticas del funnel.
    Lanza AssertionError si alguna restricción es violada.
    """
    print("\n" + "═" * 65)
    print("  VALIDACIÓN Y REPORTE DEL DATASET")
    print("═" * 65)

    n = len(df)

    # ── Validaciones lógicas ─────────────────────────────────────────────────
    assert (df["added_to_cart"] <= df["viewed_product"]).all(), \
        "FALLO: added_to_cart > viewed_product"
    assert (df["purchased"] <= df["added_to_cart"]).all(), \
        "FALLO: purchased > added_to_cart"
    assert ((df["abandoned"] == 1) == ((df["added_to_cart"] == 1) & (df["purchased"] == 0))).all(), \
        "FALLO: definición de abandoned inconsistente"
    print("  [✓] Restricciones lógicas: todas satisfechas")

    # ── Tasas del funnel ─────────────────────────────────────────────────────
    n_view     = df["viewed_product"].sum()
    n_cart     = df["added_to_cart"].sum()
    n_purchase = df["purchased"].sum()
    n_abandon  = df["abandoned"].sum()

    rate_VP = n_view / n
    rate_PC = n_cart / n_view if n_view > 0 else 0
    rate_CB = n_purchase / n_cart if n_cart > 0 else 0
    rate_CA = n_abandon / n_cart if n_cart > 0 else 0
    cvr     = n_purchase / n

    print(f"\n  FUNNEL DE CONVERSIÓN")
    print(f"  {'─'*50}")
    print(f"  Visitas totales          : {n:>10,}   (100.0%)")
    print(f"  Vistas de producto       : {n_view:>10,}   ({rate_VP:.1%})  ← objetivo: 60-70%")
    print(f"  Agregados al carrito     : {n_cart:>10,}   ({rate_PC:.1%})  ← objetivo: 25-40%")
    print(f"  Compras realizadas       : {n_purchase:>10,}   ({rate_CB:.1%})  ← objetivo: 10-20%")
    print(f"  Abandonos de carrito     : {n_abandon:>10,}   ({rate_CA:.1%})  ← objetivo: 40-60%")
    print(f"  Conversión global (V→B)  : {cvr:>10.2%}")

    # ── Distribuciones de features ───────────────────────────────────────────
    print(f"\n  DISTRIBUCIONES")
    print(f"  {'─'*50}")

    for col, vals in [
        ("source", None),
        ("device", None),
        ("campaign_type", None),
    ]:
        cnt = df[col].value_counts(normalize=True)
        print(f"\n  {col.upper()}:")
        for val, pct in cnt.items():
            bar = "█" * int(pct * 40)
            print(f"    {val:<15} {bar:<40} {pct:.1%}")

    print(f"\n  BINARIAS:")
    for col in ["returning_user", "discount_seen"]:
        pct = df[col].mean()
        print(f"    {col:<20} {pct:.1%} positivos")

    print(f"\n  NUMÉRICAS:")
    for col in ["session_time", "pages_viewed"]:
        s = df[col]
        print(f"    {col:<20} μ={s.mean():.1f}  σ={s.std():.1f}  "
              f"p50={s.median():.0f}  max={s.max()}")

    # ── Usuarios recurrentes ─────────────────────────────────────────────────
    n_users    = df["user_id"].nunique()
    returning  = df["returning_user"].mean()
    print(f"\n  USUARIOS:")
    print(f"    Sesiones totales         : {n:,}")
    print(f"    Usuarios únicos          : {n_users:,}")
    print(f"    Sesiones/usuario (media) : {n/n_users:.2f}")
    print(f"    Tasa returning_user      : {returning:.1%}")

    # ── Señal estadística (CVR por segmento) ─────────────────────────────────
    print(f"\n  SEÑAL ESTADÍSTICA (CVR por canal):")
    cvr_by_source = (
        df.groupby("source")["purchased"].mean()
          .sort_values(ascending=False)
    )
    for src, cvr_s in cvr_by_source.items():
        bar = "█" * int(cvr_s * 200)
        print(f"    {src:<15} {bar:<30} {cvr_s:.2%}")

    print(f"\n  CVR por dispositivo:")
    for dev, cvr_d in df.groupby("device")["purchased"].mean().sort_values(ascending=False).items():
        print(f"    {dev:<15} {cvr_d:.2%}")

    print("\n" + "═" * 65)


def save_dataset(df: pd.DataFrame, path: Path = OUTPUT_PATH) -> None:
    """Guarda el dataset en CSV con formato limpio."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"\n  [✓] Dataset guardado: {path}")
    print(f"      Filas   : {len(df):,}")
    print(f"      Columnas: {df.shape[1]}")
    print(f"      Tamaño  : {size_mb:.1f} MB")


# ═════════════════════════════════════════════════════════════════════════════
# PUNTO DE ENTRADA
# ═════════════════════════════════════════════════════════════════════════════

def generate_full_dataset(n: int = N_SESSIONS, seed: int = SEED) -> pd.DataFrame:
    """
    Orquesta todo el pipeline de generación del dataset.

    Returns
    -------
    pd.DataFrame
        Dataset completo y validado.
    """
    print("\n" + "▓" * 65)
    print("  GENERADOR DE DATASET SINTÉTICO — FUNNEL ECOMMERCE")
    print(f"  Sesiones objetivo: {n:,}  |  Seed: {seed}")
    print("▓" * 65 + "\n")

    rng = np.random.default_rng(seed)

    # PASO 1: Variables contextuales
    df = generate_context_variables(n, rng)

    # PASO 2: Eventos del funnel (condicionales)
    df = generate_funnel_events(df, rng)

    # PASO 3: Restricciones lógicas
    df = enforce_logical_constraints(df)

    # PASO 4: Coherencia usuarios recurrentes
    df = add_returning_user_coherence(df, rng)

    # PASO 5: Columnas finales
    df = finalize_columns(df)

    return df


if __name__ == "__main__":
    import time
    t0 = time.time()

    df = generate_full_dataset()
    validate_and_report(df)
    save_dataset(df)

    print(f"\n  Tiempo total de generación: {time.time() - t0:.1f}s")
    print("  Listo para usar en modelado.\n")
