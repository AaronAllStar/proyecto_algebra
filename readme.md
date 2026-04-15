# FunnelIQ: Ecommerce Analytics & Predictive Modeling ⬡

Este proyecto es una plataforma avanzada de análisis de datos para ecommerce que combina **Machine Learning (Naive Bayes)** y **Cálculo Diferencial (EDOs)** para modelar, predecir y simular el comportamiento de usuarios en un funnel de conversión.

![Funnel Analytics Dashboard](https://img.shields.io/badge/Status-Complete-green?style=for-the-badge)
![Tech Stack](https://img.shields.io/badge/Stack-Python_|_HTML_|_Chart.js-blue?style=for-the-badge)

## 🎯 Objetivo
Transformar datos de sesiones de usuario en insights accionables y proyecciones dinámicas. El sistema no solo analiza el pasado, sino que utiliza modelos matemáticos para predecir el impacto de decisiones estratégicas en el flujo de caja y la conversión.

---

## 🚀 Características Principales

### 1. Generación de Datos de Alta Fidelidad
Utiliza un motor de generación sintética (`synthetic_dataset_generator.py`) para crear **120,000 sesiones** con dependencias realistas:
- Influencia de canal (Email, Paid Ads, Organic, etc.).
- Comportamiento diferenciado por dispositivo (Desktop vs Mobile).
- Impacto de descuentos y recurrencia de usuarios.

### 2. Modelado Probabilístico (Naive Bayes)
Implementa un pipeline multietapa de Naive Bayes para predecir:
- **P(Ver Producto | X)**: Probabilidad de navegación profunda.
- **P(Agregar al Carrito | X)**: Intención de compra.
- **P(Comprar | X)**: Conversión final.

### 3. Simulación Dinámica con Ecuaciones Diferenciales (EDO)
Modelamos el funnel como un sistema dinámico donde los usuarios fluyen entre estados:
- **Estados**: Visitas (V), Vistas de Producto (P), Carrito (C), Compras (B) y Abandonos (A).
- **Tasas**: Convertimos las probabilidades estáticas en tasas de transición continuas para simular el comportamiento del negocio en horizontes de tiempo (ej. 90 días).

### 4. Dashboard Premium
Una interfaz visual interactiva (`dashboard.html`) construida con Vanilla CSS y Chart.js que presenta:
- KPIs en tiempo real.
- Visualización del Funnel de Conversión.
- Análisis de importancia de variables (feature importance).
- Proyecciones de estado estacionario y simulaciones de escenarios.

---

## 📂 Estructura del Proyecto

```text
├── main.py                    # Orquestador principal del pipeline
├── generate_dataset.py        # Generador de datos sintéticos
├── data_processing.py         # Limpieza, EDA y métricas base
├── naive_bayes_model.py       # Entrenamiento de modelos predictivos
├── rate_conversion.py         # Conversión: Probabilidades ➔ Tasas EDO
├── differential_model.py      # Solución del sistema de EDOs
├── simulation.py              # Simulación de escenarios "What-if"
├── business_analysis.py       # Generación de insights estratégicos
├── dashboard.html             # Interfaz de visualización de resultados
├── requirements.txt           # Dependencias del sistema
└── data/                      # Directorio de almacenamiento de datos
```

---

## 🛠️ Instalación y Uso

### 1. Clonar y preparar entorno
```bash
# Crear entorno virtual
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Ejecutar el Pipeline
El archivo `main.py` ejecuta todos los pasos secuencialmente:
```bash
python main.py
```
**Opciones adicionales:**
- `--no-plots`: Ejecuta el análisis sin generar ventanas de gráficos.
- `--days 60`: Cambia el horizonte de tiempo de la simulación.
- `--skip-data-gen`: Salta la generación de datos si ya existe el CSV.

### 3. Visualizar el Dashboard
Simplemente abre `dashboard.html` en cualquier navegador moderno para explorar los resultados integrados.

---

## 🧠 El Modelo Matemático

El corazón del proyecto utiliza un sistema de tasas de transición estimadas mediante el entrenamiento de modelos de clasificación:

$$ \frac{dV}{dt} = \alpha - (\lambda_{VP} + \mu_{V}) \cdot V(t) $$
$$ \frac{dP}{dt} = \lambda_{VP} \cdot V(t) - (\lambda_{PC} + \mu_{P}) \cdot P(t) $$

Donde $\alpha$ es la entrada de tráfico y los $\lambda$ son las tasas de conversión entre etapas, optimizadas por el modelo Naive Bayes.

---

## 📈 Resultados e Insights
El sistema identifica automáticamente cuellos de botella. Por ejemplo:
- **Insights de Dispositivo**: Revela si el CVR de móvil está infra-performando respecto a desktop.
- **Eficiencia de Canales**: Clasifica canales por ROAS y tasa de retención.
- **Escenarios**: Compara el estado actual contra un "Escenario Optimizado" (ej. mejora de 15% en UX de carrito).

---
**Desarrollado para el Proyecto de Álgebra / Inteligencia de Negocios**
