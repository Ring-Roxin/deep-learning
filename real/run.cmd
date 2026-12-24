@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=3"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu || goto failed
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" -u extract.py --resume || goto failed
"%PY%" -u reproduce.py || goto failed
"%PY%" -u visibility.py || goto failed
"%PY%" -u audit.py || goto failed
"%PY%" -u control.py || goto failed
"%PY%" -u verify10.py || goto failed
"%PY%" -u robustness.py || goto failed
"%PY%" -u extend.py || goto failed
"%PY%" -u study.py || goto failed
"%PY%" -u display_test.py || goto failed
"%PY%" -u audit_study.py || goto failed
"%PY%" -u explore.py || goto failed
"%PY%" -u gallery.py || goto failed
start "" "replay.html"
echo PASS. Predictions and training traces are in the results directory.
pause
exit /b 0
:failed
echo Run failed. Check the error above. Python 3.12 and network access are required.
pause
exit /b 1
