@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Environnement introuvable dans %PYTHON%
  echo Creez-le avec : python -m venv .venv
  echo Puis : .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)

"%PYTHON%" -m pip install -r requirements.txt || exit /b 1
"%PYTHON%" src\prepare_data.py || exit /b 1
"%PYTHON%" src\train_model.py || exit /b 1
"%PYTHON%" src\evaluate_model.py || exit /b 1

pause
