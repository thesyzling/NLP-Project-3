@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run SETUP.cmd once first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m notebook Project_3.ipynb
