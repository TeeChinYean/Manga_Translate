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
    Write-Host "模式: 纯 CPU —— 不使用 GPU，不启动 Qwen 大模型，翻译走 Google（已在运行的大模型仍会被使用）" -ForegroundColor Magenta
} elseif ($Mode -eq "gpu") {
    Remove-Item Env:CPU_ONLY -ErrorAction SilentlyContinue
    $env:LAMA_BACKEND = "auto"; $env:EXTRACT_DEVICE = "auto"; $env:MANGA_OCR_GPU_WORKER = "1"
    Write-Host "模式: GPU —— 显存够用时 LaMa / MangaOCR / 检测模型使用 GPU（串行模式的 OCR 也用 GPU）" -ForegroundColor Magenta
} else {
    Write-Host "模式: 自动 —— 检测到 GPU 才使用" -ForegroundColor Magenta
}
Write-Host ""

if ($Mode -ne "cpu") {
Write-Host "正在检测大模型推理服务状态 (Port 18088 / 18089)..." -ForegroundColor Yellow
$llm18088 = Test-NetConnection -ComputerName 127.0.0.1 -Port 18088 -WarningAction SilentlyContinue -InformationLevel Quiet
$llm18089 = Test-NetConnection -ComputerName 127.0.0.1 -Port 18089 -WarningAction SilentlyContinue -InformationLevel Quiet

if ($llm18088) {
    Write-Host "✔ Turbovec RAG 网关服务已连接 (http://127.0.0.1:18088)" -ForegroundColor Green
} elseif ($llm18089) {
    Write-Host "✔ 本地 llama-server 推理服务已连接 (http://127.0.0.1:18089)" -ForegroundColor Green
} else {
    Write-Host "⚠️ 未检测到运行中的大模型服务，正在后台自动启动 Qwen 3.5 4B..." -ForegroundColor Cyan
    $ragDir = Join-Path $ScriptDir "..\qwen_turbovec_rag"
    $launcherPy = Join-Path $ragDir "app\llm_launcher.py"
    if (Test-Path $launcherPy) {
        Start-Process -FilePath "python" -ArgumentList "app\llm_launcher.py --model 1" -WorkingDirectory $ragDir -WindowStyle Minimized
        Write-Host "   正在等待大模型加载模型权重并绑定端口 (Port 18089)..." -ForegroundColor Yellow
        for ($i = 0; $i -lt 25; $i++) {
            Start-Sleep -Seconds 1
            $check = Test-NetConnection -ComputerName 127.0.0.1 -Port 18089 -WarningAction SilentlyContinue -InformationLevel Quiet
            if ($check) {
                Write-Host "✔ Qwen 3.5 4B 大模型服务已成功就绪！" -ForegroundColor Green
                break
            }
        }
    } else {
        Write-Host "   提示: 后端会直接用 llama/ 里的 llama-server 和 models/*.gguf 启动大模型（先运行 setup_llama.ps1）。" -ForegroundColor DarkYellow
    }
}
}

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
    Write-Host "  注意: 没有登录密码，只在信任的网络使用。首次运行 Windows 防火墙会询问，选「专用网络」允许。" -ForegroundColor DarkYellow
}

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Join-Path $ScriptDir "pdf_translate")

python main.py
