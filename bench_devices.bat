@echo off
setlocal
cd /d "%~dp0"
title Device benchmark
set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" test\bench_devices.py %*
echo.
pause
