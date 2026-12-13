# ==============================================================================
# One-time setup: download the ONNX models (no PyTorch needed).
#   comic-text-detector  -> pdf_translate\data\models\onnx\comic-text-detector.onnx  (~95 MB)
#   LaMa inpainting      -> pdf_translate\data\models\onnx\lama_fp32.onnx           (~208 MB)
#   MangaOCR (ONNX)      -> pdf_translate\data\models\manga-ocr-onnx\               (~460 MB + ~117 MB int8)
# Then pdf_translate\optimize_models.py writes faster copies next to them (~230 MB, needs uv).
#
#   powershell -ExecutionPolicy Bypass -File setup_models.ps1
# Files that already exist are skipped.
# ==============================================================================
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Onnx = Join-Path $Root "pdf_translate\data\models\onnx"
$Mocr = Join-Path $Root "pdf_translate\data\models\manga-ocr-onnx"
New-Item -ItemType Directory -Force -Path $Onnx, $Mocr | Out-Null

function Get-File($Url, $Out) {
    if (Test-Path $Out) { Write-Host "  ok    $(Split-Path $Out -Leaf)" -ForegroundColor Green; return }
    Write-Host "  get   $(Split-Path $Out -Leaf) ..."
    Invoke-WebRequest $Url -OutFile "$Out.part"
    Move-Item "$Out.part" $Out -Force
}

Write-Host "[1/3] Speech-bubble detector" -ForegroundColor Yellow
Get-File "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx" (Join-Path $Onnx "comic-text-detector.onnx")

Write-Host "[2/3] LaMa inpainting" -ForegroundColor Yellow
Get-File "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx" (Join-Path $Onnx "lama_fp32.onnx")

Write-Host "[3/3] MangaOCR (ONNX)" -ForegroundColor Yellow
foreach ($f in "encoder_model.onnx", "decoder_model.onnx", "vocab.txt", "preprocessor_config.json", "generation_config.json", "special_tokens_map.json") {
    Get-File "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/$f" (Join-Path $Mocr $f)
}

Write-Host "[+] MangaOCR int8 (about 4x faster on CPU; optional)" -ForegroundColor Yellow
foreach ($f in "encoder_model_int8.onnx", "decoder_model_int8.onnx") {
    try { Get-File "https://huggingface.co/onnx-community/manga-ocr-base-ONNX/resolve/main/onnx/$f" (Join-Path $Mocr $f) }
    catch { Write-Host "  skip  $f ($($_.Exception.Message)) - the fp32 model is used" -ForegroundColor DarkYellow }
}

Write-Host "[+] Faster copies of the detector and the MangaOCR decoder (optional, same results)" -ForegroundColor Yellow
try {
    Push-Location $Root
    & uv run --with onnx --with onnxconverter-common python (Join-Path "pdf_translate" "optimize_models.py")
    if ($LASTEXITCODE -ne 0) { throw "exit code $LASTEXITCODE" }
}
catch { Write-Host "  skip  optimize_models.py ($($_.Exception.Message)) - the downloaded models are used" -ForegroundColor DarkYellow }
finally { Pop-Location }

Write-Host ""
Write-Host "Done." -ForegroundColor Cyan
