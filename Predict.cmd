@echo off
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV%" if defined MOLASTRIA_ENV set "VENV=%MOLASTRIA_ENV%\Scripts\python.exe"
if not exist "%VENV%" goto setup
set HF_HUB_OFFLINE=1
set OPENBLAS_NUM_THREADS=5
set OMP_NUM_THREADS=5
set PYTHONUTF8=1
"%VENV%" -B -m molsol.cli %*
exit /b %errorlevel%
:setup
echo No local Python 3.12 environment with MolAstria dependencies was found. See README.md.
exit /b 1
