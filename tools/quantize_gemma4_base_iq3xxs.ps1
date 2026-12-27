<#
.SYNOPSIS
    Quantizes google/gemma-4-26B-A4B Base (from ggml-org/gemma-4-26B-A4B-GGUF Q8_0, 25.02 GiB) into
    a ~10.6 GiB UD-IQ3_XXS-style GGUF for RTX 3050 6GB + 16GB RAM.
.DESCRIPTION
    Hugging Face currently publishes prebuilt UD-IQ3_XXS only for the IT model (unsloth/gemma-4-26B-A4B-it-GGUF),
    while the Base model (ggml-org/gemma-4-26B-A4B-GGUF) is provided in BF16 (47.04 GiB) and Q8_0 (25.02 GiB).
    This script downloads the Q8_0 Base GGUF (optional) and quantizes MoE experts to IQ3_XXS while keeping
    dense attention/embedding/output weights in high precision (matching Unsloth UD-IQ3_XXS layout).
#>
[CmdletBinding()]
param(
    [string]$InputQ8 = "",
    [string]$Imatrix = "",
    [string]$OutputPath = "",
    [switch]$DownloadQ8
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$G4Dir = Join-Path $Root "models\gemma4"
New-Item -ItemType Directory -Force -Path $G4Dir | Out-Null

$QuantExe = @(
    (Join-Path $Root "bin-llama-b13733\llama-quantize.exe"),
    (Join-Path $Root "bin\llama-quantize.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $QuantExe) { throw "llama-quantize.exe not found." }
$env:PATH = "$(Split-Path $QuantExe -Parent);$env:PATH"

if (-not $InputQ8) { $InputQ8 = Join-Path $G4Dir "gemma-4-26B-A4B-Q8_0.gguf" }
if (-not $OutputPath) { $OutputPath = Join-Path $G4Dir "gemma-4-26B-A4B-Base-UD-IQ3_XXS.gguf" }

if ($DownloadQ8 -and -not (Test-Path $InputQ8)) {
    $PyExe = @(
        (Join-Path $Root "python\python.exe"),
        (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $PyExe) { throw "Python not found to download ggml-org/gemma-4-26B-A4B-GGUF" }
    Write-Host "[DOWNLOAD] Fetching ggml-org/gemma-4-26B-A4B-GGUF/gemma-4-26B-A4B-Q8_0.gguf (25.02 GiB)..." -ForegroundColor Cyan
    & $PyExe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('ggml-org/gemma-4-26B-A4B-GGUF', 'gemma-4-26B-A4B-Q8_0.gguf', local_dir=r'$G4Dir'))"
    if ($LASTEXITCODE -ne 0) { throw "Download failed." }
}

if (-not (Test-Path $InputQ8)) {
    throw "Input Base GGUF not found at $InputQ8. Pass -DownloadQ8 to fetch ggml-org/gemma-4-26B-A4B-GGUF (25.02 GiB) or provide -InputQ8."
}

$qArgs = @()
if ($Imatrix -and (Test-Path $Imatrix)) {
    $qArgs += @("--imatrix", $Imatrix)
}
# UD-IQ3_XXS-style dynamic precision: keep token_embd/output/attention crisp while packing 128 MoE experts to IQ3_XXS
$qArgs += @(
    "--allow-requantize",
    "--token-embedding-type", "Q6_K",
    "--output-tensor-type", "Q6_K",
    "--tensor-type", "attn_q=Q6_K",
    "--tensor-type", "attn_k=Q6_K",
    "--tensor-type", "attn_v=Q6_K",
    "--tensor-type", "attn_output=Q6_K",
    "--tensor-type", "ffn_gate_exps=IQ3_XXS",
    "--tensor-type", "ffn_up_exps=IQ3_XXS",
    "--tensor-type", "ffn_down_exps=IQ3_XXS",
    $InputQ8,
    $OutputPath,
    "IQ3_XXS"
)

Write-Host "[QUANTIZE] Building $OutputPath from $InputQ8..." -ForegroundColor Cyan
& $QuantExe @qArgs
if ($LASTEXITCODE -ne 0) { throw "llama-quantize failed with exit code $LASTEXITCODE" }
Write-Host "[OK] Created $OutputPath ($([math]::Round((Get-Item $OutputPath).Length / 1GB, 2)) GiB)" -ForegroundColor Green
