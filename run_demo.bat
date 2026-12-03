:<<"::CMDLITERAL"
@echo off
REM ---------------------------------------------------------------------------
REM Demo FSRPPO Grupo 7 - mismo archivo para Windows (cmd) y Linux/Mac (bash).
REM   Windows:  run_demo.bat [fsr|train|backtest|todo]     (doble clic tambien sirve)
REM   Linux:    bash run_demo.bat [fsr|train|backtest|todo]
REM Sin argumento corre "todo": fsr -> train corto -> backtest.
REM El train corto sobrescribe el modelo s0, asi que se respalda y se restaura
REM antes del backtest: los resultados oficiales de outputs/ no cambian.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
set "PASO=%~1"
if "%PASO%"=="" set "PASO=todo"
set "OUT=demo_grupo7\outputs"
set "A=%OUT%\actor_fsr_AAPL_J5_s0.pt"
set "L=%OUT%\trainlog_fsr_AAPL_J5.csv"
set "PY=venv\Scripts\python.exe"

if exist "%PY%" goto :LISTO
echo [setup] Creando entorno virtual e instalando dependencias (una sola vez, ~5 min)...
python --version >nul 2>&1 || goto :NOPY
python -m venv venv || goto :ERR
"%PY%" -m pip install --quiet --upgrade pip || goto :ERR
"%PY%" -m pip install --quiet -r requirements_demo.txt || goto :ERR
:LISTO

if /i "%PASO%"=="backtest" goto :BT
if /i "%PASO%"=="train" goto :TR
echo.
echo === PASO 1: FSR de una ventana de 50 dias (AAPL, 24-ago-2015) ===
"%PY%" demo_grupo7\demo_fsrppo.py fsr --csv data\AAPL.csv --date 2015-08-24 --trials 10 || goto :ERR
echo Grafico: %OUT%\fsr_ventana.png
if /i "%PASO%"=="fsr" goto :FIN

:TR
echo.
echo === PASO 2: entrenamiento corto (5 iteraciones, 1 semilla) ===
echo (se respalda el modelo s0 y se restaura al terminar)
copy /y "%A%" "%A%.bak" >nul
if exist "%L%" copy /y "%L%" "%L%.bak" >nul
"%PY%" demo_grupo7\demo_fsrppo.py train --csv data\AAPL.csv --variant fsr --iterations 5 --seeds 1
set "RC=%ERRORLEVEL%"
move /y "%A%.bak" "%A%" >nul
if exist "%L%.bak" move /y "%L%.bak" "%L%" >nul
if not "%RC%"=="0" goto :ERR
echo Modelo s0 original restaurado.
if /i "%PASO%"=="train" goto :FIN

:BT
echo.
echo === PASO 3: backtest (7 metricas) ===
"%PY%" demo_grupo7\demo_fsrppo.py backtest --csv data\AAPL.csv || goto :ERR
echo Grafico: %OUT%\backtest_AAPL_J5.png
goto :FIN

:NOPY
echo No encuentro Python. Instala Python 3.11 o 3.12 desde python.org y marca "Add to PATH".
exit /b 1
:ERR
echo.
echo Algo fallo (ver mensaje arriba).
exit /b 1
:FIN
echo.
echo Listo.
exit /b 0
::CMDLITERAL

# ---------------------------- Linux / Mac (bash) ----------------------------
cd "$(dirname "$0")" || exit 1
PASO="${1:-todo}"
OUT="demo_grupo7/outputs"
A="$OUT/actor_fsr_AAPL_J5_s0.pt"
L="$OUT/trainlog_fsr_AAPL_J5.csv"
PY="venv/bin/python"

if [ ! -x "$PY" ]; then
  echo "[setup] Creando entorno virtual e instalando dependencias (una sola vez, ~5 min)..."
  command -v python3 >/dev/null || { echo "No encuentro python3. Instala Python 3.11 o 3.12."; exit 1; }
  python3 -m venv venv || exit 1
  "$PY" -m pip install --quiet --upgrade pip || exit 1
  "$PY" -m pip install --quiet -r requirements_demo.txt || exit 1
fi

if [ "$PASO" != "backtest" ] && [ "$PASO" != "train" ]; then
  echo; echo "=== PASO 1: FSR de una ventana de 50 dias (AAPL, 24-ago-2015) ==="
  "$PY" demo_grupo7/demo_fsrppo.py fsr --csv data/AAPL.csv --date 2015-08-24 --trials 10 || exit 1
  echo "Grafico: $OUT/fsr_ventana.png"
  [ "$PASO" = "fsr" ] && { echo; echo "Listo."; exit 0; }
fi

if [ "$PASO" != "backtest" ]; then
  echo; echo "=== PASO 2: entrenamiento corto (5 iteraciones, 1 semilla) ==="
  echo "(se respalda el modelo s0 y se restaura al terminar)"
  cp "$A" "$A.bak"; [ -f "$L" ] && cp "$L" "$L.bak"
  "$PY" demo_grupo7/demo_fsrppo.py train --csv data/AAPL.csv --variant fsr --iterations 5 --seeds 1
  RC=$?
  mv -f "$A.bak" "$A"; [ -f "$L.bak" ] && mv -f "$L.bak" "$L"
  [ "$RC" -ne 0 ] && { echo "Algo fallo (ver mensaje arriba)."; exit 1; }
  echo "Modelo s0 original restaurado."
  [ "$PASO" = "train" ] && { echo; echo "Listo."; exit 0; }
fi

echo; echo "=== PASO 3: backtest (7 metricas) ==="
"$PY" demo_grupo7/demo_fsrppo.py backtest --csv data/AAPL.csv || exit 1
echo "Grafico: $OUT/backtest_AAPL_J5.png"
echo; echo "Listo."
exit 0
