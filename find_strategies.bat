@echo off
cd /d "%~dp0"
echo === Strategy Lab: first run downloads data, please wait a few minutes ===
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -q ccxt pandas numpy
python StrategyLab.py
pause
