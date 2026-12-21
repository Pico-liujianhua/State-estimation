@echo off
setlocal
cd /d "%~dp0"
if not exist "LegRA\runtime\python.exe" (
    py -3.12 -c "import sys,shutil,pathlib,tkinter;assert sys.maxsize>2**32;src=pathlib.Path(sys.base_prefix);dst=pathlib.Path('LegRA/runtime');dst.mkdir(exist_ok=True);[shutil.copytree(src/k,dst/k,dirs_exist_ok=True,ignore=shutil.ignore_patterns('site-packages','__pycache__')) for k in ['Lib','DLLs','tcl']];[shutil.copy2(p,dst) for p in src.iterdir() if p.name.lower() in ('python.exe','pythonw.exe','python312.dll','python3.dll','license.txt') or p.name.lower().startswith('vcruntime')]"
    if errorlevel 1 goto fail
)
set "PY=LegRA\runtime\python.exe"
"%PY%" -I -m ensurepip || goto fail
"%PY%" -I -m pip install -r LegRA-Studio\requirements.txt torch==2.8.0 || goto fail
"%PY%" -I -m pip install --no-deps limxsdk==4.1.0 || goto fail
"%PY%" -I -c "import tkinter,torch,pyqtgraph;from limxsdk.robot import Robot,RobotType" || goto fail
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
"%CSC%" /nologo /target:winexe /out:LegRA-Field-Fixed.exe LegRA\Launcher.cs || goto fail
"%CSC%" /nologo /target:winexe /out:LegRA-Studio.exe LegRA-Studio\StudioLauncher.cs || goto fail
echo Ready. Open LegRA-Studio.exe or LegRA-Field-Fixed.exe.
exit /b 0
:fail
echo Setup failed. Check Python 3.12 x64, pip, LimX SDK availability and .NET Framework.
pause
exit /b 1
