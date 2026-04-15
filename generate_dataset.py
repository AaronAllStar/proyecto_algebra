"""
generate_dataset.py
-------------------
Genera un dataset sintético realista de sesiones de ecommerce.
Simula comportamiento de usuarios en un funnel de conversión con
patrones estadísticos coherentes con la realidad del mercado.

Autor: Proyecto Funnel Analytics
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIGURACIÓN DE SEMILLA Y RUTAS
# ─────────────────────────────────────────────
SEED = 42
N_SESSIONS = 15_000
OUTPUT_PATH = Path("data/ecommerce_sessions.csv")


def _sample_source(n: int, rng: np.random.Generator) -> np.ndarray:
    """Distribución realista de canales de tráfico."""
    sources = ["organic", "paid_search", "social", "email", "direct", "referral"]
    weights = [0.30, 0.25, 0.18, 0.12, 0.10, 0.05]
    return rng.choice(sources, size=n, p=weights)


def _sample_device(n: int, rng: np.random.Generator) -> np.ndarray:
    """Distribución de dispositivos (mobile dominante)."""
    devices = ["mobile", "desktop", "tablet"]
    weights = [0.55, 0.37, 0.08]
    return rng.choice(devices, size=n, p=weights)


def _sample_campaign_type(n: int, rng: np.random.Generator) -> np.ndarray:
    """Tipo de campaña de marketing."""
    types = ["brand", "performance", "retargeting", "none"]
    weights = [0.20, 0.30, 0.15, 0.35]
    return rng.choice(types, size=n, p=weights)


def _compute_view_product_prob(df: pd.DataFrame) -> np.ndarray:
    """
    Probabilidad de ver producto condicionada a features.
    Lógica: email y paid_search tienen mayor intención de compra.
    Desktop convierte más que mobile en desktop.
    """
    base = 0.50

    # Efecto canal
    source_boost = np.where(
        df["source"].isin(["email", "paid_search"]), 0.15,
        np.where(df["source"] == "social", -0.05, 0.0)
    )

    # Efecto dispositivo
    device_boost = np.where(df["device"] == "desktop", 0.05, -0.05)

    # Efecto páginas vistas
    page_boost = np.clip((df["pages_viewed"] - 2) * 0.04, -0.10, 0.20)

    # Usuarios recurrentes
    returning_boost = np.where(df["returning_user"] == 1, 0.10, 0.0)

    # Campaña activa
    campaign_boost = np.where(df["campaign_type"] == "retargeting", 0.12, 0.0)

    prob = base + source_boost + device_boost + page_boost + returning_boost + campaign_boost
    return np.clip(prob, 0.05, 0.95)


def _compute_cart_prob(df: pd.DataFrame) -> np.ndarray:
    """
    Probabilidad de añadir al carrito dado que vio producto.
    Solo aplica a filas donde viewed_product=1.
    """
    base = 0.35

    device_boost = np.where(df["device"] == "desktop", 0.08, -0.06)
    discount_boost = np.where(df["discount_seen"] == 1, 0.15, 0.0)
    returning_boost = np.where(df["returning_user"] == 1, 0.08, 0.0)
    session_boost = np.clip((df["session_time"] - 60) / 600, -0.10, 0.15)
    weekday_boost = np.where(df["weekday"].isin([4, 5, 6]), 0.05, 0.0)  # Fin de semana

    prob = base + device_boost + discount_boost + returning_boost + session_boost + weekday_boost
    return np.clip(prob, 0.05, 0.90)


def _compute_purchase_prob(df: pd.DataFrame) -> np.ndarray:
    """
    Probabilidad de compra dado que añadió al carrito.
    Solo aplica a filas donde added_to_cart=1.
    """
    base = 0.45

    source_boost = np.where(
        df["source"] == "email", 0.12,
        np.where(df["source"] == "paid_search", 0.08, 0.0)
    )
    device_boost = np.where(df["device"] == "desktop", 0.10, -0.08)
    discount_boost = np.where(df["discount_seen"] == 1, 0.18, 0.0)
    returning_boost = np.where(df["returning_user"] == 1, 0.12, 0.0)
    campaign_boost = np.where(df["campaign_type"] == "performance", 0.07, 0.0)

    prob = base + source_boost + device_boost + discount_boost + returning_boost + campaign_boost
    return np.clip(prob, 0.05, 0.95)


def generate_dataset(n: int = N_SESSIONS, seed: int = SEED) -> pd.DataFrame:
    """
    Genera el dataset completo de sesiones de ecommerce.

    Returns
    -------
    pd.DataFrame
        Dataset con variables de comportamiento y eventos del funnel.
    """
    rng = np.random.default_rng(seed)

    # ── Variables base ──────────────────────────────────────────────
    df = pd.DataFrame({
        "session_id":    np.arange(1, n + 1),
        "source":        _sample_source(n, rng),
        "device":        _sample_device(n, rng),
        "campaign_type": _sample_campaign_type(n, rng),
        "session_time":  np.clip(rng.exponential(scale=180, size=n), 10, 1800).astype(int),
        "pages_viewed":  np.clip(rng.poisson(lam=3.5, size=n), 1, 20).astype(int),
        "returning_user": rng.binomial(1, 0.28, size=n),
        "discount_seen":  rng.binomial(1, 0.22, size=n),
        "weekday":        rng.integers(0, 7, size=n),  # 0=lunes … 6=domingo
    })

    # ── Eventos del funnel (dependientes) ───────────────────────────
    p_view = _compute_view_product_prob(df)
    df["viewed_product"] = rng.binomial(1, p_view)

    p_cart = _compute_cart_prob(df)
    df["added_to_cart"] = np.where(
        df["viewed_product"] == 1,
        rng.binomial(1, p_cart),
        0
    )

    p_purchase = _compute_purchase_prob(df)
    df["purchased"] = np.where(
        df["added_to_cart"] == 1,
        rng.binomial(1, p_purchase),
        0
    )

    # Abandono: añadió al carrito pero NO compró
    df["abandoned"] = np.where(
        (df["added_to_cart"] == 1) & (df["purchased"] == 0), 1, 0
    )

    # ── Validaciones de coherencia ───────────────────────────────────
    # Garantizar dependencias lógicas del funnel
    df.loc[df["added_to_cart"] == 1, "viewed_product"] = 1
    df.loc[df["purchased"] == 1, "added_to_cart"] = 1
    df.loc[df["purchased"] == 1, "abandoned"] = 0

    return df


def save_dataset(df: pd.DataFrame, path: Path = OUTPUT_PATH) -> None:
    """Guarda el dataset en CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[✓] Dataset guardado en: {path}")
    print(f"    Sesiones totales : {len(df):,}")
    print(f"    Vistas producto  : {df['viewed_product'].sum():,} ({df['viewed_product'].mean():.1%})")
    print(f"    Añadidos carrito : {df['added_to_cart'].sum():,} ({df['added_to_cart'].mean():.1%})")
    print(f"    Compras          : {df['purchased'].sum():,} ({df['purchased'].mean():.1%})")
    print(f"    Abandonos        : {df['abandoned'].sum():,} ({df['abandoned'].mean():.1%})")


if __name__ == "__main__":
    df = generate_dataset()
    save_dataset(df)
