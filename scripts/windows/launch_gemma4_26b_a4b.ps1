<#
.SYNOPSIS
    RTX 3050 6GB + 16GB RAM launcher for Gemma 4 26B-A4B (IT + MTP assistant, or Base raw /v1/completions).
.DESCRIPTION
    Supports both variants on Windows 11 with llama.cpp MoE GPU expert cache + AVX-VNNI CPU hybrid execution:
      - -Variant it   : unsloth/gemma-4-26B-A4B-it-GGUF (gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf, 10.63 GiB)
                        + optional MTP speculative drafter (MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf, 0.43 GiB)
      - -Variant base : google/gemma-4-26B-A4B Base (gemma-4-26B-A4B-Base-UD-IQ3_XXS.gguf, ~10.6 GiB)
                        built via .\tools\quantize_gemma4_base_iq3xxs.ps1 (no chat template; use /v1/completions)
.EXAMPLE
    .\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant it -UseMtp
    .\scripts\windows\launch_gemma4_26b_a4b.ps1 -Variant base -Port 8082
#>
[CmdletBinding()]
param(
    [ValidateSet("it", "base")]
    [string]$Variant = "it",
    [switch]$UseMtp,
    [int]$DraftMax = 3,
    [int]$Port = 8081,
    [int]$Context = 4096,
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
    (Join-Path $Root "engines\llama.cpp\build\bin\Release\llama-server.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1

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

$args = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-ngl", "99",
    "-fa", "on",
    "-t", "$Threads",
    "-c", "$Context",
    "-ub", "$Ubatch",
    "-ctk", "q8_0",
    "-ctv", "q8_0"
)

# Empirically calibrated RTX 3050 6GB defaults:
#   - No MTP (Base & IT): 2400 MiB, cpu-share 0.5 -> Base 31.1 EN / 33.0 JA / 29.8 Code tok/s
#   - IT + MTP (0.43 GiB): 1700 MiB, cpu-share 0.5 -> IT 27.4 EN / 35.9 JA tok/s
$effCache = if ($MoeCacheMib -gt 0) { $MoeCacheMib } elseif ($Variant -eq "it" -and $UseMtp) { 1700 } else { 2400 }
$args += @("-cmoe", "--moe-cache-mib", "$effCache", "--moe-cache-cpu-share", "$CpuShare")

if ($Variant -eq "it" -and $UseMtp -and (Test-Path $MtpPath)) {
    $args += @("-md", $MtpPath, "--spec-type", "draft-mtp", "--spec-draft-n-max", "$DraftMax")
}

Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  Gemma 4 26B-A4B ($Variant) RTX 3050 6GB Server -> http://127.0.0.1:$Port/v1" -ForegroundColor Green
Write-Host "  Model : $(Split-Path $ModelPath -Leaf)" -ForegroundColor White
if ($Variant -eq "it" -and $UseMtp) {
    Write-Host "  MTP   : $(Split-Path $MtpPath -Leaf) (draft-mtp, n_max=$DraftMax)" -ForegroundColor Cyan
}
Write-Host "======================================================================" -ForegroundColor Green

& $LlamaServer @args
