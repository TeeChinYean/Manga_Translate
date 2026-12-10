# ==============================================================================
# PDF 漫画翻译系统启动脚本 (PowerShell)
# ==============================================================================

param(
    [ValidateSet("auto", "cpu", "gpu")]
    [string]$Mode = "auto",   # cpu = 完全用 CPU；gpu = 优先用 GPU；auto = 检测到 GPU 才用
    [switch]$Lan              # -Lan: 局域网其他设备也能访问 (HOST=0.0.0.0)
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "PDF 漫画翻译系统 [Port 8000]"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "   ⚡ PDF 漫画翻译与排版保真引擎 · Web 服务" -ForegroundColor Green
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

if ($Mode -eq "cpu") {
    $env:CPU_ONLY = "1"; $env:LAMA_BACKEND = "onnx"; $env:EXTRACT_DEVICE = "cpu"; $env:MANGA_OCR_GPU_WORKER = "0"
    Write-Host "模式: 纯 CPU —— 不使用 GPU，Qwen 在 CPU 上跑（较慢）" -ForegroundColor Magenta
} elseif ($Mode -eq "gpu") {
    Remove-Item Env:CPU_ONLY -ErrorAction SilentlyContinue
    # OCR stays on the CPU: on the 4 GB card GPU OCR stalled the LLM (re-measured 2026-12-10)
    $env:LAMA_BACKEND = "auto"; $env:EXTRACT_DEVICE = "cpu"; $env:MANGA_OCR_GPU_WORKER = "1"
    Write-Host "模式: GPU —— LaMa 可用 GPU；OCR 留在 CPU（4GB 卡上 GPU OCR 会拖慢大模型，2026-12-10 实测）" -ForegroundColor Magenta
} else {
    Write-Host "模式: 自动 —— 检测到 GPU 才使用" -ForegroundColor Magenta
}
Write-Host ""

# 后端会自己启动 llama-server（llama\ + models\*.gguf，先运行 setup_llama.ps1）
Write-Host ""
Write-Host "正在启动 PDF 翻译后端服务 (http://127.0.0.1:8000)..." -ForegroundColor Green
Write-Host "• 本地操作界面: http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host "• 浏览器将在 2 秒后自动打开..." -ForegroundColor Gray
Write-Host "--------------------------------------------------------" -ForegroundColor DarkGray
Write-Host ""

$browserJob = [powershell]::Create().AddScript({
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:8000"
})
$browserJob.BeginInvoke() | Out-Null

if ($Lan) {
    $env:HOST = "0.0.0.0"
    $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } | Select-Object -ExpandProperty IPAddress
    foreach ($ip in $ips) { Write-Host "• 局域网访问: http://${ip}:8000" -ForegroundColor Cyan }
    Write-Host "  登录密码会显示在下面（可用 APP_PASSWORD 自己设定）。首次运行 Windows 防火墙会询问，选「专用网络」允许。" -ForegroundColor DarkYellow
}

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$py = Join-Path $ScriptDir ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[!] 没有 .venv —— 先运行 setup_env.ps1。暂时使用系统 python。" -ForegroundColor DarkYellow
    $py = "python"
}
Set-Location (Join-Path $ScriptDir "pdf_translate")

& $py main.py
