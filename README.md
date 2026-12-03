# FSRPPO — Grupo 7 (UDP)

Réplica del paper **Wang & Wang (2024)**, *An adaptive financial trading strategy based on proximal
policy optimization and financial signal representation* (FSRPPO), Engineering Applications of
Artificial Intelligence 138, 109365. Trabajo del ramo Procesamiento Digital de Señales (UDP).

Integrantes: Leandro Norambuena, Diego Caña, Diego Mena y Rafael Fuentes.

## La idea del paper

Antes de que un agente de aprendizaje por refuerzo decida comprar, mantener o vender, se limpia la
serie de precios:

1. Se toma una ventana de 50 cierres y se normaliza (z-score).
2. Se descompone con **CEESMDAN** en componentes (IMFs + residuo).
3. Se calcula el **exponente de Hurst** (MRS) de cada componente.
4. Se conservan y suman solo las de **H > 0,5** (memoria larga, tendencia); las de H ≤ 0,5 se
   descartan como ruido. Esa suma es la **FSR** (Financial Signal Representation).
5. Un agente **PPO** opera sobre la FSR. Acción (a1, a2) ∈ [0,1]²: a1 < 1/3 compra, a1 > 2/3 vende,
   en medio mantiene; a2 fija el monto (1.000 a 10.000). Recompensa de la ec. 11, comisión 0,015 %.

## Repositorio base

Parte de la implementación **no oficial** de juandzambrano21
(https://github.com/juandzambrano21/financial-trading-ppo); los autores del paper no publicaron código.
Este repo es su versión corregida y ampliada. El `main.py` y el `README` originales **no** siguen el
paper (indicadores técnicos, pesos de portafolio, otra recompensa), por eso no se usan.

## Qué agregamos y qué corregimos

| Dónde | Qué |
|---|---|
| `demo_grupo7/demo_fsrppo.py` | Script con los subcomandos `fsr`, `features`, `train` y `backtest`, fiel al paper |
| `run_demo.bat` | Corre la demo completa en Windows y Linux (mismo archivo) |
| `demo_grupo7/README_DEMO.md` | Guion de la demo, detalle del script y resultados |
| `demo_grupo7/outputs/` | Features FSR, modelos (3 semillas × 2 variantes), logs y resultados de las 10 acciones |
| `data/` | Precios diarios 2000–2017 de AAPL, MSFT, GE, JNJ, PG, WMT, XOM, AT&T, Moutai y Ping An |
| `presentacion/` | Presentación del grupo (pptx), guion para los 4 integrantes (md y pdf) |

Correcciones al repo base (las 2 primeras ya están aplicadas; diff en `demo_grupo7/fixes_grupo7.patch`):

1. `esmd.py` (bug): la IMF se tomaba como la media de los splines en vez de la señal tamizada; salían
   siempre 20 IMFs. Ahora salen 2–4, como en el paper.
2. `ceesmdan.py` (rendimiento): cada ruido se re-descomponía para cada IMF; ahora se descompone una vez.
3. En el script, `SequentialBuffer` entrega las transiciones en orden temporal (GAE las recorre como
   trayectoria; el buffer original las desordenaba).
4. En el script, la acción determinista usa la media de la Beta, (2p+1)/4, y no la sigmoide p: se evalúa
   la misma política que se entrenó.
5. En el script, validación sin fuga: se entrena con el 80 % inicial del período de entrenamiento y se
   elige el mejor modelo con el 20 % final.

## Cómo correr (desde la raíz del repo)

**Atajo:** un solo archivo para Windows y Linux/Mac que crea el entorno (la primera vez) y corre los 3 pasos.
El `train` corto respalda y restaura el modelo s0, así que `outputs/` no cambia.

```bash
run_demo.bat              # Windows (también doble clic)
bash run_demo.bat         # Linux / Mac
# opcional: run_demo.bat fsr | train | backtest
```

O paso a paso:

Funciona en Windows y Linux (probado en Linux con Python 3.12). Se necesita Python 3.11 o 3.12 y
`numpy<2`.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements_demo.txt     # o setup_windows.bat / setup_mac_linux.sh

# 1. FSR de una ventana (~3 s) -> demo_grupo7/outputs/fsr_ventana.png
python demo_grupo7/demo_fsrppo.py fsr --csv data/AAPL.csv --date 2015-08-24 --trials 10

# 2. Entrenamiento corto (~30 s). Ojo: sobrescribe el modelo de la semilla 0
python demo_grupo7/demo_fsrppo.py train --csv data/AAPL.csv --variant fsr --iterations 5 --seeds 1

# 3. Backtest (~5 s): 7 métricas y gráfico FSRPPO vs PPO sin FSR vs Buy & Hold vs MACD
python demo_grupo7/demo_fsrppo.py backtest --csv data/AAPL.csv
```

Por defecto entrena con 2008–2014 y prueba desde ene-2015 hasta oct-2017, con J = 5, 40 iteraciones y
3 semillas. Las features FSR ya vienen calculadas; recalcular las de una acción (`features`) toma ~25 min.
Opciones útiles: `--workers N` (procesos de `features`) y `--cores N` (fija la ejecución a N núcleos; solo
en Windows). Para otra acción: `--csv data/MSFT.csv`, corriendo primero `features`, luego `train` y `backtest`.

## Resultados (AAPL, prueba ene-2015 → oct-2017, promedio de 3 semillas)

| Estrategia | CRR | Sharpe | Máx. drawdown |
|---|---|---|---|
| FSRPPO (con FSR) | +7,2 % | −0,02 | 26,5 % |
| PPO sin FSR | +13,9 % | 0,12 | 29,4 % |
| Buy & Hold | +51,0 % | 0,57 | 30,4 % |
| MACD(12,26,9) | +72,8 % | 1,20 | 18,3 % |

Con las 10 acciones, el Sharpe promedio es 0,24 (FSRPPO), 0,22 (PPO sin FSR), 0,41 (Buy & Hold) y 0,03
(MACD). FSRPPO supera a PPO sin FSR en 6 de 10, pero con 3 semillas la diferencia no se distingue del
azar; Buy & Hold gana en 7 de 10. Tabla completa en `demo_grupo7/README_DEMO.md`.

**No reproducimos las ganancias del paper** (+250 % de retorno y Sharpe 0,91 en 6 acciones chinas).
Diferencias: otro mercado y otras acciones, J = 5 en vez de un J más alto, 40 iteraciones en vez de 200
épocas y 3 semillas en vez de 10. Esto no es una recomendación de inversión.
