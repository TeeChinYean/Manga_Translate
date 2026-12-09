# ==============================================================================
# One-time setup: download llama.cpp (llama-server) + a Qwen 3.5 4B GGUF model.
# No Docker. Files go to .\llama\ and .\models\ (both git-ignored).
#
#   powershell -ExecutionPolicy Bypass -File setup_llama.ps1                 # NVIDIA (CUDA 12)
#   powershell -ExecutionPolicy Bypass -File setup_llama.ps1 -Backend vulkan # AMD / Intel GPU
#   powershell -ExecutionPolicy Bypass -File setup_llama.ps1 -Backend cpu
#   ... -Mtp                                                                 # model with MTP head (faster, auto-used)
#   ... -Repo unsloth/Qwen3.5-4B-GGUF -Quant Q4_K_M                          # other model / quant
# ==============================================================================
param(
    [ValidateSet("cuda", "vulkan", "cpu")]
    [string]$Backend = "cuda",
    [string]$Repo = "unsloth/Qwen3.5-4B-GGUF",
    [string]$Quant = "Q4_K_M",
    [switch]$Mtp
)
if ($Mtp -and -not $PSBoundParameters.ContainsKey("Repo")) { $Repo = "prithivMLmods/Qwen3.5-4B-MTP-GGUF" }
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is 10x faster without the progress bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$LlamaDir = Join-Path $Root "llama"
$ModelDir = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $LlamaDir, $ModelDir | Out-Null

# --- 1. llama.cpp ------------------------------------------------------------
$exe = Get-ChildItem -Path $LlamaDir -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($exe) {
    Write-Host "[1/2] llama-server already present: $($exe.FullName)" -ForegroundColor Green
} else {
    Write-Host "[1/2] Finding newest llama.cpp build with Windows $Backend files..." -ForegroundColor Yellow
    switch ($Backend) {
        "cuda"   { $patterns = @('^llama-b\d+-bin-win-cuda-12[\d.]*-x64\.zip$', '^cudart-llama-bin-win-cuda-12[\d.]*-x64\.zip$') }
        "vulkan" { $patterns = @('^llama-b\d+-bin-win-vulkan-x64\.zip$') }
        "cpu"    { $patterns = @('^llama-b\d+-bin-win-cpu-x64\.zip$') }
    }
    # "releases/latest" can be a release without Windows zips (e.g. v1.1.1): scan recent ones instead
    $releases = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30" -Headers @{ "User-Agent" = "manga-translate" }
    $rel = $releases | Where-Object { $r = $_; @($patterns | Where-Object { $p = $_; -not ($r.assets | Where-Object { $_.name -match $p }) }).Count -eq 0 } | Select-Object -First 1
    if (-not $rel) { throw "No recent release has all of: $($patterns -join ', '). Download by hand from https://github.com/ggml-org/llama.cpp/releases and unzip into $LlamaDir" }
    foreach ($pat in $patterns) {
        $asset = $rel.assets | Where-Object { $_.name -match $pat } | Select-Object -First 1
        $zip = Join-Path $env:TEMP $asset.name
        Write-Host "      downloading $($asset.name) ($([math]::Round($asset.size/1MB)) MB)..."
        Invoke-WebRequest $asset.browser_download_url -OutFile $zip
        Expand-Archive -Path $zip -DestinationPath $LlamaDir -Force
        Remove-Item $zip
    }
    Write-Host "      llama.cpp $($rel.tag_name) installed in $LlamaDir" -ForegroundColor Green
}

# --- 2. GGUF model -----------------------------------------------------------
$gguf = Get-ChildItem -Path $ModelDir -Filter "*.gguf" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch "mmproj" -and (-not $Mtp -or $_.Name -match "mtp") } | Select-Object -First 1
if ($gguf) {
    Write-Host "[2/2] Model already present: $($gguf.Name)" -ForegroundColor Green
} else {
    Write-Host "[2/2] Looking up $Quant in huggingface.co/$Repo ..." -ForegroundColor Yellow
    $info = Invoke-RestMethod "https://huggingface.co/api/models/$Repo"
    $file = $info.siblings.rfilename | Where-Object { $_ -match "$Quant\.gguf$" -and $_ -notmatch "mmproj" } | Select-Object -First 1
    if (-not $file) { throw "No *$Quant.gguf in $Repo. Files: $($info.siblings.rfilename -join ', ')" }
    $leaf = Split-Path $file -Leaf
    # "MTP" in the name: the app picks this model first and turns MTP on when the file has MTP layers
    if ($Mtp -and $leaf -notmatch "mtp") { $leaf = $leaf -replace "\.gguf$", "-MTP.gguf" }
    $out = Join-Path $ModelDir $leaf
    Write-Host "      downloading $file (about 3 GB, takes a while)..."
    Invoke-WebRequest "https://huggingface.co/$Repo/resolve/main/$file" -OutFile "$out.part"
    Move-Item "$out.part" $out -Force
    Write-Host "      saved $out" -ForegroundColor Green
}

Write-Host ""
Write-Host "Done. Start the app with start_web_app.bat (add 'lan' to open it to other devices)." -ForegroundColor Cyan
