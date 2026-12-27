<#
.SYNOPSIS
    Builds the custom mixed-precision `Inkling-2-Mini-Base-6GB-Turbo.gguf` (~9.60 GiB, 3.16 BPW)
    specifically engineered for RTX 3050 6GB VRAM + 16GB DDR5 RAM.
.DESCRIPTION
    Applies an asymmetric loop-aware quantization layout verified via `llama-quantize --dry-run`:
      - All attention & dense weights  : Q8_0 (matches Mantissa IK2_DENSE=q8 planar kernels)
      - output.weight (LM head)        : Q5_K (reclaims ~166 MiB permanent VRAM = +56 expert cache slots)
      - token_embd.weight              : Q8_0 (host-side lookup)
      - Looped core [blk.6..17] down   : IQ4_NL (keeps 3x-visited core high precision, Ampere IQ MMA!)
      - Outer layers [blk.0..5,18..23] down : Q2_0 (halves outer down_proj size 182->91 MiB, Ampere Q2_0 MMA!)
      - All layers gate_up_exps        : IQ2_S (2.5 bpw imatrix-guided, Ampere IQ2_S MMA + AVX-VNNI CPU lane!)
    Best quality: quantize from BF16 GGUF with an importance matrix (imatrix).
.EXAMPLE
    .\tools\quantize_base_6gb_turbo.ps1 -InputModel .\models\Inkling-2-Mini-Base-BF16.gguf -Imatrix .\models\imatrix.gguf
    .\tools\quantize_base_6gb_turbo.ps1 -InputModel .\models\Inkling-2-Mini-Base-AD-IQ2_S.gguf -DryRun -AllowRequantize
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [string]$InputModel,
    [string]$OutputModel = "",
    [string]$Imatrix = "",
    [int]$Threads = 8,
    [switch]$AllowRequantize,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $OutputModel) {
    $OutputModel = Join-Path $RepoRoot "models\Inkling-2-Mini-Base-6GB-Turbo.gguf"
}

$QuantExe = @(
    (Join-Path $RepoRoot "build-llama-cuda\bin\llama-quantize.exe"),
    (Join-Path $RepoRoot "build-llama-cuda\bin\Release\llama-quantize.exe"),
    (Join-Path $RepoRoot "build-llama-cpu\bin\llama-quantize.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $QuantExe) {
    throw "llama-quantize.exe not found. Build Track B first with .\scripts\windows\setup_and_build.ps1 -Engine llamacpp"
}

$argsList = @()
if ($DryRun) { $argsList += "--dry-run" }
if ($AllowRequantize) { $argsList += "--allow-requantize" }
if ($Imatrix) { $argsList += @("--imatrix", $Imatrix) }

$argsList += @(
    "--output-tensor-type", "q5_k",
    "--token-embedding-type", "q8_0",
    "--tensor-type", "attn_.*=q8_0",
    "--tensor-type", "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_down_exps=q2_0",
    "--tensor-type", "blk\.(6|7|8|9|10|11|12|13|14|15|16|17)\.ffn_down_exps=iq4_nl",
    "--tensor-type", "ffn_gate_up_exps=iq2_s",
    "--tensor-type", "ffn_gate_exps=iq2_s",
    "--tensor-type", "ffn_up_exps=iq2_s",
    $InputModel,
    $OutputModel,
    "IQ2_S",
    "$Threads"
)

Write-Host "[QUANTIZE] Running Base-6GB-Turbo recipe..." -ForegroundColor Cyan
Write-Host "  Binary : $QuantExe" -ForegroundColor Gray
Write-Host "  Input  : $InputModel" -ForegroundColor Gray
Write-Host "  Output : $OutputModel" -ForegroundColor Gray
& $QuantExe @argsList
if ($LASTEXITCODE -ne 0) { throw "llama-quantize failed with exit code $LASTEXITCODE." }
Write-Host "[OK] Base-6GB-Turbo recipe completed." -ForegroundColor Green
