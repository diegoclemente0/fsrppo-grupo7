# Demo FSRPPO — Grupo 7

Paper: Wang & Wang (2024), *An adaptive financial trading strategy based on proximal
policy optimization and financial signal representation*, EAAI 138, 109365.
Repositorio base: https://github.com/juandzambrano21/financial-trading-ppo
(implementación **no oficial**; los autores del paper no publicaron código).

## 1. Instalación (una vez, ~5 min)

```bash
git clone https://github.com/juandzambrano21/financial-trading-ppo
cd financial-trading-ppo
# copiar aquí la carpeta demo_grupo7/ y data/ de este zip
git apply demo_grupo7/fixes_grupo7.patch      # 2 correcciones al repo (ver §4)
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install "numpy<2" scipy pandas matplotlib torch gymnasium scikit-learn yfinance tqdm
```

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

## 4. Problemas que encontramos en el repositorio

1. **ESMD (bug, corregido en el patch)**: la IMF se tomaba como la curva media de
   los splines en lugar de la señal tamizada; el residuo nunca perdía extremos y
   *siempre* salían 20 IMFs. Con la corrección salen 2–4, como en el paper.
2. **CEESMDAN (rendimiento, en el patch)**: cada ruido blanco se re-descomponía
   en cada IMF; ahora se descompone una vez. Aun así cuesta ~1 s por ventana con J = 5.
3. **GAE sobre transiciones desordenadas (corregido en el script)**: el buffer entrega
   las transiciones en orden aleatorio y GAE las recorre como si fueran una trayectoria.
4. **Acción determinista ≠ política entrenada (corregido en el script)**: al evaluar se
   usaba la salida sigmoide p, pero al entrenar se muestrea de Beta(2p+1, 3−2p), cuya media es (2p+1)/4.
5. El `main.py` del repo no sigue el paper (usa indicadores técnicos, pesos de
   portafolio y otra recompensa) y con J = 100 no termina en un tiempo razonable.

## 5. Nuestros resultados (AAPL, prueba ene-2015 → oct-2017, promedio de 3 semillas)

| Estrategia | CRR | Sharpe | Máx. drawdown |
|---|---|---|---|
| FSRPPO (con FSR) | +0,1 % | −0,21 | 31,0 % |
| PPO sin FSR | +9,1 % | 0,02 | 29,0 % |
| Buy & Hold | +51,0 % | 0,57 | 30,4 % |
| MACD(12,26,9) | +72,8 % | 1,20 | 18,3 % |

**No reproducimos las ganancias del paper.** Diferencias con el paper: otro mercado
y otra acción, J = 5 en CEESMDAN, 40 iteraciones en vez de 200 épocas, 3 semillas en vez de 10.
