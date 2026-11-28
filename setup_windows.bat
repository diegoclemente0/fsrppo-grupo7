@echo off
REM Ejecutar con doble clic o desde la terminal dentro de esta carpeta
python --version || (echo Instala Python 3.11 o 3.12 desde python.org y marca "Add to PATH" & pause & exit /b 1)
python -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements_demo.txt
git apply --check demo_grupo7\fixes_grupo7.patch 2>nul && echo (El parche ya viene aplicado en este zip, no hace falta)
echo.
echo Listo. Prueba: python demo_grupo7\demo_fsrppo.py fsr --csv data\AAPL.csv --date 2015-08-24 --trials 10
pause
