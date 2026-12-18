@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run SETUP.cmd once first.
  pause
  exit /b 1
)
rem A virtual environment can inherit Python packages without their Jupyter UI files.
for /f "delims=" %%P in ('.venv\Scripts\python.exe -c "import sys; print(sys.base_prefix)"') do set "BASE_PYTHON=%%P"
set "PATH=%BASE_PYTHON%;%BASE_PYTHON%\Library\bin;%BASE_PYTHON%\Scripts;%PATH%"
set "JUPYTERLAB_DIR=%BASE_PYTHON%\share\jupyter\lab"
if exist ".venv\share\jupyter\lab\schemas\@jupyter-notebook" set "JUPYTERLAB_DIR=%CD%\.venv\share\jupyter\lab"
if not exist "%JUPYTERLAB_DIR%\schemas\@jupyterlab" (
  echo Jupyter interface files are missing. Run SETUP.cmd first.
  pause
  exit /b 1
)
echo Opening Project 3 in Jupyter. Keep this window open while working.
".venv\Scripts\python.exe" -m notebook Project_3.ipynb --ServerApp.ip=127.0.0.1 --ServerApp.port=8893 --ServerApp.use_redirect_file=False --ServerApp.open_browser=True --MultiKernelManager.default_kernel_name=nlp-project-3
if errorlevel 1 pause
