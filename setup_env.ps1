# ==============================================================================
# One-time setup: Python environment in .venv with uv (no PyTorch).
# uv also downloads Python 3.12 itself when it is not installed.
#
#   powershell -ExecutionPolicy Bypass -File setup_env.ps1
#   powershell -ExecutionPolicy Bypass -File setup_env.ps1 -Torch   # + old PyTorch path (large)
# ==============================================================================
param([switch]$Torch)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/2] Installing uv (https://docs.astral.sh/uv/) ..." -ForegroundColor Yellow
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
} else {
    Write-Host "[1/2] uv found: $(uv --version)" -ForegroundColor Green
}

Write-Host "[2/2] Creating .venv from uv.lock ..." -ForegroundColor Yellow
if ($Torch) { uv sync --frozen --extra torch } else { uv sync --frozen }
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }

Write-Host ""
Write-Host "Done. Next: setup_models.ps1 (once), then .\start_web_app.bat" -ForegroundColor Cyan
