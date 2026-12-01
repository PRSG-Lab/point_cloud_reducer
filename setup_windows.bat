@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if not errorlevel 1 (
  py -3 scripts\setup_env.py
) else (
  python scripts\setup_env.py
)
if errorlevel 1 (
  echo Setup failed. Python 3.12 through 3.15 is required.
  pause
  exit /b 1
)
echo Setup completed. Run launch_windows.bat.
pause
endlocal
