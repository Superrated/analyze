@echo off
rem Disco Dasco Song Analyzer: double-click this file. The first time takes a few minutes (it installs everything).
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python is not installed yet.
  echo Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH" in the installer.
  echo Then double-click this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo First start: installing. This takes a few minutes...
  py -3 -m venv .venv || goto :fail
  ".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
  ".venv\Scripts\python.exe" -m pip install --quiet -e . || goto :fail
)
".venv\Scripts\python.exe" -m dasco_analyze
pause
exit /b 0
:fail
echo Something went wrong while installing. Scroll up to see the error.
pause
exit /b 1
