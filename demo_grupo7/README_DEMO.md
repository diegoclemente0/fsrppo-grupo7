# Demo FSRPPO — Grupo 7

Paper: Wang & Wang (2024), *An adaptive financial trading strategy based on proximal
policy optimization and financial signal representation*, EAAI 138, 109365.
Repositorio base: https://github.com/juandzambrano21/financial-trading-ppo
(implementación **no oficial**; los autores del paper no publicaron código).

## 1. Instalación (una vez, ~5 min)

```bash
git clone https://github.com/diegoclemente0/fsrppo-grupo7
cd fsrppo-grupo7
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements_demo.txt
```

Las 2 correcciones al repo base (ESMD y CEESMDAN) **ya están aplicadas** en este repo: no hay que hacer
`git apply` del patch (`fixes_grupo7.patch` queda solo como registro del diff).

## 2. Guion de la demo en vivo (~3 min)

| Paso | Comando | Qué mostrar / decir |
|---|---|---|
| 1. FSR en vivo (~3 s) | `python demo_grupo7/demo_fsrppo.py fsr --csv data/AAPL.csv --date 2015-08-24 --trials 10` | Se descompone una ventana de 50 días en IMFs; las de H ≤ 0,5 (rojas) son ruido y se eliminan; abrir `demo_grupo7/outputs/fsr_ventana.png` y compararlo con la Fig. 10 del paper. |
| 2. Entrenamiento corto (~30 s) | `python demo_grupo7/demo_fsrppo.py train --csv data/AAPL.csv --variant fsr --iterations 5 --seeds 1` | El agente PPO interactúa con el mercado 2008–2014; mostrar cómo sube el valor del portafolio de entrenamiento. **Ojo:** esto sobrescribe el modelo s0; para la demo final usar los modelos ya entrenados (o volver a entrenar con 40 iteraciones y 3 semillas, ~2 min). |
| 3. Backtest (~5 s) | `python demo_grupo7/demo_fsrppo.py backtest --csv data/AAPL.csv` | Tabla con las 7 métricas del paper y gráfico `outputs/backtest_AAPL_J5.png`: FSRPPO vs. PPO sin FSR vs. Buy & Hold vs. MACD. |

Las features FSR de todo el período ya vienen precalculadas en
`outputs/fsr_AAPL_J5.npz` (calcularlas toma ~25 min con 2 núcleos).

Con internet, se puede usar cualquier acción de Yahoo Finance:
`--ticker MSFT --start 2010-01-01 --end 2022-12-30 --test-start 2019-01-01`
(primero `features`, que es lo lento, después `train` y `backtest`).

## 3. Qué hace el script

- **FSR (sec. 2.1)**: ventana de 50 precios → z-score → CEESMDAN del repo → Hurst (MRS)
  del repo para cada componente → se suman solo las de H > 0,5.
- **Entorno (sec. 2.3)**: acción (a1, a2) ∈ [0,1]²: a1 < 1/3 compra, > 2/3 vende,
  si no mantiene; a2 fija el monto entre 1.000 y 10.000. Recompensa de la ec. 11
  con comisión de 0,015 %. Capital inicial 10.000.
- **Agente**: `PPOAgent`, `ActorNetwork` y `CriticNetwork` del repo (2 × 256, Tanh,
  política Beta, clip 0,2, GAE λ = 1, entropía 0,01).
- **Métricas (Tabla 2)**: CRR, ARR, AVR, MD, Sharpe (Rf = 2,7855 %), Calmar, Sortino.

## 4. Problemas que encontramos en el repositorio base

1. **ESMD (bug, corregido en el patch)**: la IMF se tomaba como la curva media de
   los splines en lugar de la señal tamizada; el residuo nunca perdía extremos y
   *siempre* salían 20 IMFs. Con la corrección salen 2–4, como en el paper.
2. **CEESMDAN (rendimiento, en el patch)**: cada ruido blanco se re-descomponía
   en cada IMF; ahora se descompone una vez. Aun así cuesta ~1 s por ventana con J = 5.
3. **GAE sobre transiciones desordenadas (corregido en el script)**: el buffer entrega
   las transiciones en orden aleatorio y GAE las recorre como si fueran una trayectoria.
4. **Acción determinista ≠ política entrenada (corregido en el script)**: al evaluar se
   usaba la salida sigmoide p, pero al entrenar se muestrea de Beta(2p+1, 3−2p), cuya media es (2p+1)/4.
5. **Validación con fuga (corregido en el script)**: el modelo se elegía con datos que también se usaban para
   entrenar; ahora se entrena con el 80 % inicial y se valida con el 20 % final.
6. El `main.py` del repo base no sigue el paper (usa indicadores técnicos, pesos de
   portafolio y otra recompensa) y con J = 100 no termina en un tiempo razonable.

## 5. Nuestros resultados (prueba desde ene-2015, promedio de 3 semillas)

Todos entrenados con validación sin fuga (80 % inicial del train para entrenar,
20 % final solo para elegir el mejor modelo), J = 5, 40 iteraciones, 3 semillas.

### AAPL (prueba ene-2015 → oct-2017)

| Estrategia | CRR | Sharpe | Máx. drawdown |
|---|---|---|---|
| FSRPPO (con FSR) | +7,2 % | −0,02 | 26,5 % |
| PPO sin FSR | +13,9 % | 0,12 | 29,4 % |
| Buy & Hold | +51,0 % | 0,57 | 30,4 % |
| MACD(12,26,9) | +72,8 % | 1,20 | 18,3 % |

### Las 10 acciones (CRR / Sharpe / máx. drawdown)

| Acción | FSRPPO | PPO sin FSR | Buy & Hold | MACD |
|---|---|---|---|---|
| AAPL | +7,2 % / −0,02 / 26,5 % | +13,9 % / +0,12 / 29,4 % | +51,0 % / +0,57 / 30,4 % | +72,8 % / +1,20 / 18,3 % |
| MSFT | +52,7 % / +0,66 / 17,3 % | +38,2 % / +0,58 / 20,7 % | +77,6 % / +0,88 / 16,5 % | +10,0 % / +0,04 / 20,6 % |
| ATT | +9,7 % / +0,05 / 14,9 % | +9,8 % / +0,05 / 14,0 % | +29,3 % / +0,45 / 15,4 % | +16,0 % / +0,27 / 12,4 % |
| GE | −10,4 % / −0,51 / 22,0 % | −3,9 % / −0,34 / 21,6 % | +0,4 % / −0,14 / 27,1 % | −4,7 % / −0,32 / 20,9 % |
| JNJ | +19,6 % / +0,43 / 10,2 % | +14,4 % / +0,24 / 14,0 % | +40,7 % / +0,73 / 12,8 % | +12,0 % / +0,15 / 18,1 % |
| MOUTAI | +103,3 % / +1,46 / 12,2 % | +143,4 % / +1,39 / 22,8 % | +216,6 % / +1,67 / 33,6 % | +56,6 % / +0,75 / 30,8 % |
| PG | +16,8 % / +0,28 / 14,9 % | +15,4 % / +0,23 / 14,2 % | +12,3 % / +0,10 / 24,4 % | −1,5 % / −0,36 / 15,2 % |
| PINGAN | +20,8 % / +0,15 / 35,5 % | +33,5 % / +0,39 / 29,3 % | +6,1 % / −0,02 / 45,3 % | +11,2 % / +0,06 / 42,7 % |
| WMT | +13,5 % / +0,14 / 18,4 % | +10,9 % / +0,08 / 14,7 % | +8,8 % / +0,01 / 36,4 % | −14,4 % / −0,64 / 32,2 % |
| XOM | −1,1 % / −0,29 / 14,7 % | −7,0 % / −0,52 / 15,4 % | −2,2 % / −0,19 / 25,1 % | −22,2 % / −0,87 / 27,7 % |

Mejor Sharpe por acción: Buy & Hold 6, FSRPPO 2 (PG, WMT), PPO sin FSR 1 (PINGAN), MACD 1 (AAPL).
FSRPPO supera a PPO sin FSR en Sharpe en 6 de 10 acciones, y tiene menor
drawdown que Buy & Hold en 9 de 10.

**No reproducimos las ganancias del paper.** Diferencias con el paper: otro mercado
y otra acción, J = 5 en CEESMDAN, 40 iteraciones en vez de 200 épocas, 3 semillas en vez de 10.
