@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=3"
set "TASK=main"
if /i "%~1"=="all" set "TASK=all"
if not "%~1"=="" if /i not "%~1"=="all" (
  echo Usage: run.cmd [all]
  exit /b 2
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu || goto failed
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" -u pipeline.py %TASK% || goto failed
if "%TASK%"=="all" (
  start "" "results\blind\lab.html"
) else (
  start "" "replay.html"
  pause
)
exit /b 0
:failed
echo Run failed. Check the error above. Python 3.12 and network access are required.
pause
exit /b 1
