@echo off
setlocal EnableExtensions
title PixelKit Image Processing Lab
cd /d "%~dp0"

set "VENV=%~dp0.venv"
set "PYTHON=%VENV%\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Creating virtual environment...
    py -3 -m venv "%VENV%"
    if errorlevel 1 (
        echo Failed to create the virtual environment. Make sure Python 3.10+ is installed and the py launcher is available.
        pause
        exit /b 1
    )
)

if not exist "%PYTHON%" (
    echo The virtual environment Python executable was not created.
    pause
    exit /b 1
)

echo Installing or verifying dependencies with:
echo "%PYTHON%"
"%PYTHON%" -m pip install --upgrade pip
if errorlevel 1 (
    echo Failed to upgrade pip.
    pause
    exit /b 1
)

"%PYTHON%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

echo Starting PixelKit Python...
"%PYTHON%" "%~dp0app.py"

endlocal
