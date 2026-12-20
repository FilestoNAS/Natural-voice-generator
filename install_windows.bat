@echo off
REM Natural Voice Generator - one-time install for Windows (NVIDIA GPU, incl. RTX 50-series)
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.11 first:  winget install Python.Python.3.11
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating a Python 3.11 environment in .venv ...
  py -3.11 -m venv .venv
  if errorlevel 1 (
    echo Could not create the environment. Is Python 3.11 installed?  winget install Python.Python.3.11
    pause
    exit /b 1
  )
)
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip
echo.
echo [1/3] Installing PyTorch with CUDA 12.8 (about 3 GB, this takes a while) ...
%PY% -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto fail
echo.
echo [2/3] Installing the app's libraries ...
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo.
echo [3/3] Installing Chatterbox Multilingual V3 (without its old PyTorch pin) ...
%PY% -m pip install --force-reinstall --no-deps "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@ab55923c27757c90cfcc407baa57dc25a7d25217"
if errorlevel 1 goto fail
echo.
%PY% check_setup.py
echo.
echo Done. Start the app with start_windows.bat
pause
exit /b 0

:fail
echo.
echo Installation failed. Scroll up to see the error, or send it to Claude.
pause
exit /b 1
