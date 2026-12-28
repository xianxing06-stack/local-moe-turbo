<#
.SYNOPSIS
    Local MoE Turbo launcher for Gemma 4 26B-A4B (IT + MTP assistant, or Base raw /v1/completions).
.DESCRIPTION
    Supports both variants on Windows 10/11 with llama.cpp MoE GPU expert cache + AVX2/AVX-VNNI CPU hybrid
    execution (or automatic full GPU offload on 12GB+ VRAM GPUs):
      - -Variant it   : unsloth/gemma-4-26B-A4B-it-GGUF (gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf, 10.63 GiB)
                        + optional MTP speculative drafter (MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf, 0.43 GiB)
      - -Variant base : google/gemma-4-26B-A4B Base (gemma-4-26B-A4B-Base-UD-IQ3_XXS.gguf, 10.63 GiB)
                        built via .\tools\quantize_gemma4_base_iq3xxs.ps1 (no chat template; use /v1/completions)
.EXAMPLE
    .\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant it -UseMtp
    .\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant it -UseMtp -NoThinking
    .\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant base -Port 8082
#>
[CmdletBinding()]
param(
    [ValidateSet("it", "base")]
    [string]$Variant = "it",
    [switch]$UseMtp,
    [switch]$NoThinking,
    [int]$DraftMax = 3,
    [int]$Port = 8081,
    [int]$Context = 8192,
    [int]$Parallel = 1,
    [int]$CacheRamMib = 512,
    [int]$Threads = 8,
    [int]$Ubatch = 512,
    [int]$MoeCacheMib = 0,
    [double]$CpuShare = 0.5,
    [string]$ModelPath = "",
    [string]$MtpPath = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

$PyExe = @(
    (Join-Path $Root "python\python.exe"),
    (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

$LlamaServer = @(
    (Join-Path $Root "bin-llama-b13733\llama-server.exe"),
    (Join-Path $Root "bin\llama-server.exe"),
    (Join-Path $Root "engines\llama.cpp\build\bin\Release\llama-server.exe"),
    (Get-Command llama-server -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if (-not $LlamaServer) { throw "llama-server.exe not found." }
$BinDir = Split-Path $LlamaServer -Parent
$env:PATH = "$BinDir;$env:PATH"

$G4Dir = Join-Path $Root "models\gemma4"
New-Item -ItemType Directory -Force -Path $G4Dir | Out-Null

if ($Variant -eq "it") {
    if (-not $ModelPath) { $ModelPath = Join-Path $G4Dir "gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf" }
    if (-not $MtpPath)   { $MtpPath   = Join-Path $G4Dir "MTP\mtp-gemma-4-26B-A4B-it-Q8_0.gguf" }
    if (-not (Test-Path $ModelPath)) {
        if (-not $PyExe) { throw "Python not found to auto-download $ModelPath" }
        Write-Host "[DOWNLOAD] Fetching unsloth/gemma-4-26B-A4B-it-GGUF (UD-IQ3_XXS, 10.63 GiB)..." -ForegroundColor Cyan
        & $PyExe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('unsloth/gemma-4-26B-A4B-it-GGUF', 'gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf', local_dir=r'$G4Dir'))"
        if ($LASTEXITCODE -ne 0) { throw "Failed to download Gemma 4 26B-A4B-it UD-IQ3_XXS" }
    }
    if ($UseMtp -and -not (Test-Path $MtpPath)) {
        if (-not $PyExe) { throw "Python not found to auto-download $MtpPath" }
        Write-Host "[DOWNLOAD] Fetching MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf (0.43 GiB)..." -ForegroundColor Cyan
        & $PyExe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('unsloth/gemma-4-26B-A4B-it-GGUF', 'MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf', local_dir=r'$G4Dir'))"
        if ($LASTEXITCODE -ne 0) { throw "Failed to download Gemma 4 MTP drafter" }
    }
} else {
    if (-not $ModelPath) { $ModelPath = Join-Path $G4Dir "gemma-4-26B-A4B-Base-UD-IQ3_XXS.gguf" }
    if (-not (Test-Path $ModelPath)) {
        throw "Base GGUF not found at $ModelPath. Build it first via: .\tools\quantize_gemma4_base_iq3xxs.ps1 (since HF only publishes ggml-org/gemma-4-26B-A4B-GGUF BF16/Q8_0 for Base)."
    }
    $UseMtp = $false
}

# Detect live free VRAM (MiB) and free RAM (GiB) to auto-scale across 6GB / 8GB / 12GB+ GPUs
$freeVramMib = 0
try {
    $nvOut = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($nvOut -and ($nvOut.Trim() -match '^\d+$')) {
        $freeVramMib = [int]$nvOut.Trim()
    }
} catch {}

$freeRamGib = 0.0
try {
    $osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
    if ($osInfo) {
        $freeRamGib = [math]::Round($osInfo.FreePhysicalMemory / 1048576.0, 2)
    }
} catch {}

if ($Context -lt 512) { throw "Context must be >= 512 (got $Context)." }

# Auto-size GPU MoE cache with -np 1 and q8_0 KV (NOTE: never use q4_0 KV on Gemma 4):
#   - 12GB+ free VRAM (when -MoeCacheMib 0): full GPU offload (no -cmoe)
#   - <12GB free VRAM: reserve ~350 MiB VRAM headroom so browser/DWM never trigger WDDM VRAM spill
$hasMtp = ($Variant -eq "it" -and $UseMtp -and (Test-Path $MtpPath))
$kvExtraMib = 0
$totalKvTokens = $Context * $Parallel
if ($totalKvTokens -gt 4096) {
    # Gemma 4 26B-A4B uses Hybrid SWA (25 SWA layers + 5 full-attention layers), so q8_0 KV grows ~60-90 MiB per +4096 tokens
    $kvExtraMib = [int][math]::Ceiling((($totalKvTokens - 4096) / 4096.0) * 90.0)
}
if ($hasMtp) {
    $fullGpuThreshold = 13100 + $kvExtraMib
} else {
    $fullGpuThreshold = 12600 + $kvExtraMib
}
$useHybridCache = $true
$effCache = 0

if ($MoeCacheMib -gt 0) {
    $effCache = $MoeCacheMib
} elseif ($freeVramMib -ge $fullGpuThreshold) {
    $useHybridCache = $false
} elseif ($freeVramMib -gt 0) {
    $baseOverhead = if ($hasMtp) { 2900 } else { 2450 }
    $headroomMib  = 350
    $maxCap       = 8800
    $rawCache     = $freeVramMib - $baseOverhead - $kvExtraMib - $headroomMib
    $snapped      = [int]([math]::Floor($rawCache / 50.0) * 50)
    $effCache     = [math]::Max(1200, [math]::Min($maxCap, $snapped))
} else {
    $effCache = if ($hasMtp) { 1850 } else { 2350 }
}

$args = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-ngl", "99",
    "-fa", "on",
    "-np", "$Parallel",
    "-t", "$Threads",
    "-c", "$Context",
    "-ub", "$Ubatch",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--cache-ram", "$CacheRamMib"
)

if ($useHybridCache) {
    $args += @("-cmoe", "--moe-cache-mib", "$effCache", "--moe-cache-cpu-share", "$CpuShare")
}

if ($hasMtp) {
    $args += @("-md", $MtpPath, "--spec-type", "draft-mtp", "--spec-draft-n-max", "$DraftMax")
}

if ($Variant -eq "it" -and $NoThinking) {
    $args += @("--reasoning", "off")
}

Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  Local MoE Turbo - Gemma 4 26B-A4B ($Variant) -> http://127.0.0.1:$Port" -ForegroundColor Green
Write-Host "  API   : http://127.0.0.1:$Port/v1  (Web UI: http://127.0.0.1:$Port)" -ForegroundColor White
Write-Host "  Model : $(Split-Path $ModelPath -Leaf)" -ForegroundColor White
if ($hasMtp) {
    Write-Host "  MTP   : $(Split-Path $MtpPath -Leaf) (draft-mtp, n_max=$DraftMax)" -ForegroundColor Cyan
}
$thinkMode = if ($Variant -eq "it") { if ($NoThinking) { "off" } else { "auto (pass -NoThinking to disable)" } } else { "n/a" }
$offloadDesc = if ($useHybridCache) { "--moe-cache-mib $effCache --moe-cache-cpu-share $CpuShare" } else { "full-gpu-offload" }
Write-Host "  Config: -np $Parallel -c $Context $offloadDesc --cache-ram $CacheRamMib | thinking=$thinkMode" -ForegroundColor Gray
if ($freeVramMib -gt 0 -or $freeRamGib -gt 0) {
    Write-Host "  Host  : Free VRAM=$freeVramMib MiB | Free RAM=$freeRamGib GiB" -ForegroundColor Gray
}
if ($useHybridCache -and $freeRamGib -gt 0 -and $freeRamGib -lt 8.5) {
    Write-Host "  [WARN] Free RAM ($freeRamGib GiB) < 8.5 GiB: close heavy apps/tabs if first-turn speed drops due to SSD paging." -ForegroundColor Yellow
}
Write-Host "======================================================================" -ForegroundColor Green

& $LlamaServer @args
