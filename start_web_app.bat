@echo off
setlocal
cd /d "%~dp0"
title PDF Manga Translation System [Port 8000]

echo ========================================================
echo    PDF Manga Translation Service (Port 8000)
echo ========================================================
echo.

:: 0. Mode:  start_web_app.bat [auto ^| cpu ^| gpu] [lan]   (no argument = auto: GPU only when one is detected)
::    lan = also reachable from other devices on the network (HOST=0.0.0.0, login password printed at start)
set "MODE=%~1"
if /i "%MODE%"=="lan" (set "MODE=auto" & set "LAN=1")
if /i "%~2"=="lan" set "LAN=1"
if "%MODE%"=="" set "MODE=auto"
if "%LAN%"=="1" (
    set "HOST=0.0.0.0"
    echo LAN mode: open http://^<this PC's IP^>:8000 on another device. The login password is printed below.
    ipconfig | findstr /c:"IPv4"
)
if /i "%MODE%"=="cpu" (
    set "CPU_ONLY=1"
    set "LAMA_BACKEND=onnx"
    set "EXTRACT_DEVICE=cpu"
    set "MANGA_OCR_GPU_WORKER=0"
    echo Mode: CPU only - no GPU is used; Qwen runs on the CPU, slow.
) else if /i "%MODE%"=="gpu" (
    set "CPU_ONLY="
    set "LAMA_BACKEND=auto"
    rem GPU extraction stays off: on the 4 GB card it stalled the LLM, re-measured 2026-12-10
    set "EXTRACT_DEVICE=cpu"
    set "MANGA_OCR_GPU_WORKER=1"
    echo Mode: GPU - LaMa may use the GPU; OCR stays on the CPU because it stalls the LLM on a 4 GB card.
) else (
    echo Mode: auto - the GPU is used only when one is detected.
)
echo.

:: 1. Auto-release port 8000 if occupied by old instance
for /f "tokens=5" %%p in ('netstat -aon ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo Releasing previously occupied Port 8000 PID %%p
    taskkill /f /pid %%p >nul 2>&1
)

:: 2. The backend starts llama-server itself (llama\ + models\*.gguf, see setup_llama.ps1).

:: 3. Launch browser
echo.
echo Launching browser at http://127.0.0.1:8000
start "" "http://127.0.0.1:8000"

:: 4. Start FastAPI backend
:: Python from the project .venv (setup_env.ps1 / uv); system python only as a fallback
set "PY=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%~dp0.venv\Scripts\python.exe" echo [!] .venv not found - run setup_env.ps1 first. Using system python.
echo Starting FastAPI backend server
cd /d "%~dp0pdf_translate"
"%PY%" main.py

pause
