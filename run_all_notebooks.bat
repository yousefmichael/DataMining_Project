@echo off
setlocal EnableExtensions

REM Always run from the folder containing this script
cd /d "%~dp0"

echo ========================================================================
echo   DATA MINING PROJECT - ONE-CLICK JUPYTER NOTEBOOK RUNNER
echo ========================================================================
echo.

set "NO_PAUSE=0"
set "EXTRA_ARGS="
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"
if /I "%~1"=="--no-jupyter" (
    set "NO_PAUSE=1"
    set "EXTRA_ARGS=--no-jupyter"
)

set "PY_CMD="

REM 1. Prefer a local project virtual environment if it already exists
if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
    goto :run_script
)

REM 2. Check installed Python interpreters that already have all required packages
for %%C in ("py -3.12" "py -3.11" "py -3.10" "py -3" "python" "python3") do (
    %%~C -c "import numpy, pandas, matplotlib, seaborn, sklearn, apyori, nbformat, nbclient, ipykernel, notebook" >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=%%~C"
        goto :run_script
    )
)

REM 3. Otherwise find any Python 3.9+, create .venv, and install requirements.txt
set "BASE_PY="
for %%C in ("py -3" "python" "python3") do (
    %%~C -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
    if not errorlevel 1 (
        set "BASE_PY=%%~C"
        goto :setup_venv
    )
)

echo [ERROR] Python 3.9+ was not found on this computer.
echo Please install Python from https://www.python.org/downloads/
echo (Make sure to check "Add Python to PATH" during installation.)
echo.
set "EXIT_CODE=1"
goto :finish

:setup_venv
echo Required packages not found in default Python.
echo Creating local virtual environment (.venv) and installing requirements.txt ...
echo.
%BASE_PY% -m venv ".venv"
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    set "EXIT_CODE=1"
    goto :finish
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies from requirements.txt.
    set "EXIT_CODE=1"
    goto :finish
)
set "PY_CMD=.venv\Scripts\python.exe"

:run_script
echo Using Python: %PY_CMD%
echo.
%PY_CMD% "run_all_notebooks.py" %EXTRA_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

:finish
echo.
if "%EXIT_CODE%"=="0" (
    echo Finished cleanly!
) else (
    echo Finished with errors ^(exit code %EXIT_CODE%^).
)
if "%NO_PAUSE%"=="0" (
    echo.
    pause
)
exit /b %EXIT_CODE%
