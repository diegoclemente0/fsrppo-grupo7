#!/usr/bin/env bash
set -e
python3 --version
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements_demo.txt
echo
echo "Listo. Prueba: python demo_grupo7/demo_fsrppo.py fsr --csv data/AAPL.csv --date 2015-08-24 --trials 10"
