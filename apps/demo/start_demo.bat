@echo off
rem Demo for the defence: opens http://127.0.0.1:8800/
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
set OPENBLAS_NUM_THREADS=2
".venv\Scripts\python.exe" apps\demo\server.py %*
pause
