<#
.SYNOPSIS
    Quantizes google/gemma-4-26B-A4B Base (from ggml-org/gemma-4-26B-A4B-GGUF Q8_0, 25.02 GiB) into
    a ~10.63 GiB exact Unsloth UD-IQ3_XXS-matched GGUF for consumer GPUs (6GB+ VRAM, 16GB+ RAM).
.DESCRIPTION
    Mirrors the exact verified tensor-type layout of unsloth/gemma-4-26B-A4B-it-GGUF (UD-IQ3_XXS):
      - token_embd.weight                     : Q6_K
      - blk.0..28 attn_{q,k,v,output}         : Q6_K
      - blk.0..28 ffn_{gate,up} (shared FFN)  : Q6_K
      - blk.0..29 ffn_down (shared FFN)       : Q8_0
      - blk.0..28 ffn_gate_up_exps (or g/u)   : IQ2_S
      - blk.0..28 ffn_down_exps               : IQ4_NL
      - blk.29    attn_{q,k,output}, ffn_*    : Q8_0 (except ffn_gate_up_exps: IQ3_S)
    Uses imatrix_unsloth.gguf_file (54.3 MB) automatically if -Imatrix is not provided.
#>
[CmdletBinding()]
param(
    [string]$InputQ8 = "",
    [string]$Imatrix = "",
    [string]$OutputPath = "",
    [int]$Threads = 8,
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

$PyExe = @(
    (Join-Path $Root "python\python.exe"),
    (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if (-not $InputQ8) { $InputQ8 = Join-Path $G4Dir "gemma-4-26B-A4B-Q8_0.gguf" }
if (-not $Imatrix) { $Imatrix = Join-Path $G4Dir "imatrix_unsloth.gguf_file" }
if (-not $OutputPath) { $OutputPath = Join-Path $G4Dir "gemma-4-26B-A4B-Base-UD-IQ3_XXS.gguf" }

if (-not (Test-Path $Imatrix) -and $PyExe) {
    Write-Host "[DOWNLOAD] Fetching imatrix_unsloth.gguf_file (54.3 MB)..." -ForegroundColor Cyan
    & $PyExe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('unsloth/gemma-4-26B-A4B-it-GGUF', 'imatrix_unsloth.gguf_file', local_dir=r'$G4Dir'))"
}

if ($DownloadQ8 -and -not (Test-Path $InputQ8)) {
    if (-not $PyExe) { throw "Python not found to download ggml-org/gemma-4-26B-A4B-GGUF" }
    Write-Host "[DOWNLOAD] Fetching ggml-org/gemma-4-26B-A4B-GGUF/gemma-4-26B-A4B-Q8_0.gguf (25.02 GiB)..." -ForegroundColor Cyan
    & $PyExe -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('ggml-org/gemma-4-26B-A4B-GGUF', 'gemma-4-26B-A4B-Q8_0.gguf', local_dir=r'$G4Dir'))"
    if ($LASTEXITCODE -ne 0) { throw "Download failed." }
}

if (-not (Test-Path $InputQ8)) {
    throw "Input Base GGUF not found at $InputQ8. Pass -DownloadQ8 to fetch ggml-org/gemma-4-26B-A4B-GGUF (25.02 GiB) or provide -InputQ8."
}

$qArgs = @("--allow-requantize")
if ($Imatrix -and (Test-Path $Imatrix)) {
    $qArgs += @("--imatrix", $Imatrix)
}
# Exact Unsloth UD-IQ3_XXS recipe (verified against unsloth/gemma-4-26B-A4B-it-GGUF):
# Order matters in llama-quantize: first matching regex wins, so put blk.29 overrides BEFORE general rules.
$qArgs += @(
    "--token-embedding-type", "Q6_K",
    "--output-tensor-type", "Q6_K",
    "--tensor-type", "blk\.29\.attn_(q|k|output)\.weight=Q8_0",
    "--tensor-type", "blk\.29\.ffn_(gate|up|down)\.weight=Q8_0",
    "--tensor-type", "blk\.29\.ffn_down_exps\.weight=Q8_0",
    "--tensor-type", "blk\.29\.ffn_(gate_up|gate|up)_exps\.weight=IQ3_S",
    "--tensor-type", "attn_(q|k|v|output)\.weight=Q6_K",
    "--tensor-type", "ffn_(gate|up)\.weight=Q6_K",
    "--tensor-type", "ffn_down\.weight=Q8_0",
    "--tensor-type", "ffn_(gate_up|gate|up)_exps\.weight=IQ2_S",
    "--tensor-type", "ffn_down_exps\.weight=IQ4_NL",
    $InputQ8,
    $OutputPath,
    "IQ3_XXS",
    "$Threads"
)

Write-Host "[QUANTIZE] Building $OutputPath (UD-IQ3_XXS layout, threads=$Threads)..." -ForegroundColor Cyan
$prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
& $QuantExe @qArgs
$rc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($rc -ne 0) { throw "llama-quantize failed with exit code $rc" }
Write-Host "[OK] Created $OutputPath ($([math]::Round((Get-Item $OutputPath).Length / 1GB, 2)) GiB)" -ForegroundColor Green
