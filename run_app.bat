@echo off
rem ===================================================================
rem  Ghalib - Urdu podcast emotion app  (Streamlit)
rem  One-click launcher for Windows: double-click this file.
rem
rem  1. finds a Python interpreter (3.11-3.13 preferred)
rem  2. creates .venv next to this file (first run only)
rem  3. installs streamlit_app\requirements.txt (first run only)
rem  4. starts the app on http://127.0.0.1:8501 and opens the browser
rem ===================================================================
setlocal EnableExtensions
title Ghalib - Urdu podcast emotion app
cd /d "%~dp0"

set "APP=streamlit_app\app.py"
set "REQ=streamlit_app\requirements.txt"
set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\.deps-installed"
set "PORT=8501"

if not exist "%APP%" goto :no_app
if not exist "%REQ%" goto :no_app

if not exist "%PY%" goto :make_venv
if not exist "%STAMP%" goto :install
goto :run

rem ---------------------------------------------------------------- venv
:make_venv
set "BOOTSTRAP="
for %%V in (3.13 3.12 3.11) do (
    if not defined BOOTSTRAP py -%%V -c "import sys" >nul 2>&1 && set "BOOTSTRAP=py -%%V"
)
if not defined BOOTSTRAP python -c "import sys" >nul 2>&1 && set "BOOTSTRAP=python"
if not defined BOOTSTRAP goto :no_python

echo [1/3] Creating the virtual environment in "%VENV%" ...
%BOOTSTRAP% -m venv "%VENV%"
if errorlevel 1 goto :venv_failed
%BOOTSTRAP% -c "import sys; print('      Python ' + '.'.join(map(str, sys.version_info[:3])))"

rem ------------------------------------------------------------- install
:install
echo.
echo [2/3] Installing dependencies - this happens once and takes a few minutes.
echo       torch is the large one (~200 MB CPU wheel), then transformers and streamlit.
"%PY%" -m pip install --upgrade pip --quiet
"%PY%" -m pip install --disable-pip-version-check -r "%REQ%"
if errorlevel 1 goto :install_failed
echo ok> "%STAMP%"

rem ----------------------------------------------------------------- run
:run
echo.
echo [3/3] Starting Streamlit on http://127.0.0.1:%PORT%
echo       The first run downloads the e5 encoder (~1.1 GB) into the Hugging Face
echo       cache; later runs reuse it and start in seconds.
echo       Close this window, or press Ctrl+C, to stop the app.
echo.
rem Streamlit asks for an email on its very first run unless it runs headless;
rem headless also stops it from opening the browser, so we open it ourselves
rem once the server has had a few seconds to bind the port.
start "Ghalib browser" /min cmd /c "timeout /t 8 /nobreak >nul & explorer http://127.0.0.1:%PORT%"
"%PY%" -m streamlit run "%APP%" --server.address 127.0.0.1 --server.port %PORT% --server.headless true --browser.gatherUsageStats false
set "EXITCODE=%ERRORLEVEL%"
echo.
if not "%EXITCODE%"=="0" echo The app stopped with exit code %EXITCODE%.
if not "%EXITCODE%"=="0" pause
exit /b %EXITCODE%

rem -------------------------------------------------------------- errors
:no_app
echo.
echo [error] Cannot find "%APP%" or "%REQ%".
echo         Keep this file in the project folder, next to the streamlit_app folder.
echo.
pause
exit /b 1

:no_python
echo.
echo [error] No working Python was found.
echo         Install Python 3.11-3.13 from https://www.python.org/downloads/windows/
echo         and tick "Add python.exe to PATH" during setup, then run this file again.
echo.
pause
exit /b 1

:venv_failed
echo.
echo [error] Could not create the virtual environment.
echo         Delete the .venv folder if it exists and run this file again.
echo.
pause
exit /b 1

:install_failed
echo.
echo [error] "pip install" failed. Read the first red error above.
echo         Common cause: no internet, or a corporate proxy blocking pypi.org.
echo         Fix it and run this file again; the venv is reused.
echo.
pause
exit /b 1
