@echo off
cd /d "%~dp0"
if exist "runtime\python.exe" (
  "runtime\python.exe" -E -s -X utf8 field.py
  if errorlevel 1 pause
  exit /b
)
py -3.11 field.py
if errorlevel 1 pause
