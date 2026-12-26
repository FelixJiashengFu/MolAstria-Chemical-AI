@echo off
setlocal
cd /d "%~dp0"
set "VENV=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%VENV%" if defined MOLASTRIA_ENV set "VENV=%MOLASTRIA_ENV%\Scripts\pythonw.exe"
if not exist "%VENV%" goto setup
start "" "%VENV%" "%~dp0start_desktop.py"
exit /b 0
:setup
echo No local Python 3.12 environment with MolAstria dependencies was found.
echo See README.md. This package does not automatically install or download software.
pause
exit /b 1
