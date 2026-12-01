@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment is missing. Run setup_windows.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pcreducer
if errorlevel 1 (
  echo The application could not start. Review the error above.
  pause
  exit /b 1
)
endlocal
