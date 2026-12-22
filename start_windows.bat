@echo off
REM Natural Voice Generator - start the app and open it in your browser
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The app is not installed yet. Run install_windows.bat first.
  pause
  exit /b 1
)
REM Packages added after the first install (quiet, only when missing)
.venv\Scripts\python.exe -c "import sounddevice" 2>nul || .venv\Scripts\python.exe -m pip install -q "sounddevice==0.5.2"
.venv\Scripts\python.exe app.py %*
pause
