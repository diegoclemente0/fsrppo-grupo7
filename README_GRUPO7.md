# FSRPPO — Grupo 7 (UDP)

## El paper

Wang & Wang (2024), *An adaptive financial trading strategy based on proximal policy
optimization and financial signal representation* (FSRPPO), Engineering Applications of
Artificial Intelligence 138, 109365.

La idea: antes de que un agente de aprendizaje por refuerzo decida si comprar, mantener o vender,
se limpia la serie de precios. Cada ventana de 50 días se descompone con CEESMDAN en componentes
(IMFs), se calcula el exponente de Hurst de cada una y se conservan solo las que tienen
H > 0,5 (tendencia); el resto se trata como ruido. Un agente PPO opera sobre esa señal limpia.

## Repositorio base

Este proyecto parte de la implementación **no oficial** de juandzambrano21:
https://github.com/juandzambrano21/financial-trading-ppo
(los autores del paper no publicaron código).

## Qué agregamos nosotros

| Archivo | Qué es |
|---|---|
| `demo_grupo7/demo_fsrppo.py` | Script de la demo: `fsr`, `features`, `train`, `backtest` |
| `demo_grupo7/README_DEMO.md` | Guion de la demo, detalles y nuestros resultados |
| `demo_grupo7/fixes_grupo7.patch` | Diff de las dos correcciones al repo base |
| `demo_grupo7/outputs/` | Features FSR precalculadas, modelos entrenados y resultados de AAPL |
| `data/AAPL.csv` | Precios diarios de AAPL, 2000–2017 |
| `requirements_demo.txt` | Dependencias de la demo |
| `README_GRUPO7.md` | Este archivo |

## Qué corregimos en el repo base

Hay dos archivos corregidos (diff completo en `demo_grupo7/fixes_grupo7.patch`).
**Las correcciones ya están aplicadas en este repo**, así que no hace falta aplicar el patch.

1. `fsrppo/signal_processing/esmd.py` (bug): la IMF se tomaba como la curva media de los
   splines en lugar de la señal tamizada. Por eso el residuo nunca perdía extremos y siempre
   salían 20 IMFs. Con la corrección salen 2–4, como en el paper.
2. `fsrppo/signal_processing/ceesmdan.py` (rendimiento): cada ruido blanco se volvía a
   descomponer para cada IMF. Ahora se descompone una sola vez y se reutiliza.

## Cómo correr la demo

```bash
git clone https://github.com/diegoclemente0/fsrppo-grupo7
cd fsrppo-grupo7
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements_demo.txt

# 1. FSR de una ventana (~3 s) -> demo_grupo7/outputs/fsr_ventana.png
python demo_grupo7/demo_fsrppo.py fsr --csv data/AAPL.csv --date 2015-08-24 --trials 10

# 2. Entrenamiento corto (~30 s). Ojo: sobrescribe el modelo de la semilla 0
python demo_grupo7/demo_fsrppo.py train --csv data/AAPL.csv --variant fsr --iterations 5 --seeds 1

# 3. Backtest (~5 s): 7 métricas y gráfico FSRPPO vs PPO sin FSR vs Buy&Hold vs MACD
python demo_grupo7/demo_fsrppo.py backtest --csv data/AAPL.csv
```

Las features FSR de AAPL ya vienen calculadas en `demo_grupo7/outputs/`. Calcularlas de nuevo
(`features`) toma ~25 min. Para otra acción (requiere internet): `--ticker MSFT --start 2010-01-01
--end 2022-12-30 --test-start 2019-01-01`, corriendo primero `features`, después `train` y `backtest`.

Más detalles y resultados en [`demo_grupo7/README_DEMO.md`](demo_grupo7/README_DEMO.md).
