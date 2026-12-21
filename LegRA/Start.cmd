@echo off
setlocal
cd /d "%~dp0"
if exist "runtime\python.exe" (
  "runtime\python.exe" -E -s -X utf8 field.py
  if errorlevel 1 pause
  exit /b
)
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "import tkinter,struct;assert struct.calcsize('P')==8"
if errorlevel 1 goto failed
if not exist ".venv\sdk.ok" (
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-index --find-links wheels limxsdk==4.1.0
  if errorlevel 1 goto failed
  ".venv\Scripts\python.exe" -c "from limxsdk.robot import Robot,RobotType; assert callable(Robot);print(RobotType.PointFoot)"
  if errorlevel 1 goto failed
  echo OK > ".venv\sdk.ok"
)
".venv\Scripts\python.exe" field.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python 3.11 x64 with Tcl/Tk, Python Launcher and Microsoft Visual C++ x64 runtime. See README.md.
pause
exit /b 1
