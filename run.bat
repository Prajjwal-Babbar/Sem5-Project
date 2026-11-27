@echo off
title SkinInsight Launcher
setlocal

REM ---- Settings: change APP_PATH if app.py is in a different folder ----
set "APP_PATH=C:\Desktop\School\Project_dermaAI\frontend\app.py"

REM ---- Move to the folder this .bat file is in ----
cd /d "%~dp0"

REM ---- Check that app.py exists ----
if not exist "%APP_PATH%" (
    echo [ERROR] Could not find %APP_PATH%
    echo Edit APP_PATH at the top of this file to point to your app.py.
    pause
    exit /b 1
)

REM ---- Use the project virtual environment if it exists ----
if exist ".venv\Scripts\activate.bat" (
    echo Using virtual environment: .venv
    call ".venv\Scripts\activate.bat"
) else if exist "Project.venv\Scripts\activate.bat" (
    echo Using virtual environment: Project.venv
    call "Project.venv\Scripts\activate.bat"
) else (
    echo [WARNING] No virtual environment found. Using system Python.
)

REM ---- Check that streamlit is installed ----
python -m streamlit --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Streamlit is not installed in this environment.
    echo Run: pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo Starting SkinInsight at http://localhost:8501
echo Press Ctrl+C in this window to stop the app.
echo.

REM ---- Open the browser after a short delay ----
start "" cmd /c "timeout /t 3 >nul & start http://localhost:8501"

python -m streamlit run "%APP_PATH%"

echo.
echo SkinInsight has stopped.
pause
endlocal