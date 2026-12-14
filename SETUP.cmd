@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  if exist "%USERPROFILE%\anaconda3\python.exe" (
    "%USERPROFILE%\anaconda3\python.exe" -m venv --system-site-packages .venv
  ) else (
    py -3.12 -m venv --system-site-packages .venv
  )
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m ipykernel install --user --name nlp-project-3 --display-name "NLP Project 3 (Python)"
if errorlevel 1 goto failed
echo Setup complete. No LLM weights were downloaded.
pause
exit /b 0
:failed
echo Setup failed. Read the error above.
pause
exit /b 1
