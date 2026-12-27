<#
.SYNOPSIS
    Resumable Hugging Face model & tokenizer downloader for Inkling-2-Mini-Base on RTX 3050 6GB.
.PARAMETER Variant
    balanced      : Downloads AD-IQ2_S (10.84 GiB) + Inkling-2 tokenizer [Recommended]
    quality       : Downloads AD-IQ3_XXS (11.79 GiB) + Inkling-2 tokenizer
    both          : Downloads both AD-IQ2_S and AD-IQ3_XXS + tokenizer
    varloop       : Downloads kozhash dynamic loop router + converts to IK2R binary (plus instructions for TML-d24-varloop-research)
.EXAMPLE
    .\scripts\windows\download_models.ps1 -Variant balanced
#>
[CmdletBinding()]
param(
    [ValidateSet("balanced", "quality", "both", "varloop")]
    [string]$Variant = "balanced",
    [string]$ModelsDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $ModelsDir) {
    $ModelsDir = Join-Path $RepoRoot "models"
}
$TokDir = Join-Path $RepoRoot "engines\mantissa\ik2\tokenizer"
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
New-Item -ItemType Directory -Force -Path $TokDir | Out-Null

$py = if (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { "py" }

function Download-HfFile([string]$Repo, [string]$Filename, [string]$OutDir) {
    Write-Host "[DL] $Repo :: $Filename -> $OutDir" -ForegroundColor Cyan
    $code = @"
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id='$Repo', filename='$Filename', local_dir=r'$OutDir')
print('[OK] Saved:', p)
"@
    & $py -c $code
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $Repo/$Filename. Ensure huggingface_hub is installed (pip install huggingface_hub)."
    }
}

# Always fetch Inkling-2-Mini-Base tokenizer files for Mantissa serve/server.py
Write-Host "`n--- Downloading Inkling-2-Mini-Base tokenizer files ---" -ForegroundColor Yellow
foreach ($tf in @("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")) {
    try {
        Download-HfFile -Repo "thinkingmachines/Inkling-2-Mini-Base" -Filename $tf -OutDir $TokDir
    } catch {
        Write-Warning "Optional tokenizer file $tf skipped: $_"
    }
}

if ($Variant -eq "balanced" -or $Variant -eq "both") {
    Write-Host "`n--- Downloading AD-IQ2_S (10.84 GiB, Recommended for RTX 3050 6GB + 16GB RAM) ---" -ForegroundColor Green
    Download-HfFile -Repo "AtomicChat/Inkling-2-Mini-Base-GGUF" -Filename "Inkling-2-Mini-Base-AD-IQ2_S.gguf" -OutDir $ModelsDir
}

if ($Variant -eq "quality" -or $Variant -eq "both") {
    Write-Host "`n--- Downloading AD-IQ3_XXS (11.79 GiB, Near-Lossless Quality Profile) ---" -ForegroundColor Green
    Download-HfFile -Repo "AtomicChat/Inkling-2-Mini-Base-GGUF" -Filename "Inkling-2-Mini-Base-AD-IQ3_XXS.gguf" -OutDir $ModelsDir
}

if ($Variant -eq "varloop") {
    Write-Host "`n--- Downloading kozhash Dynamic Loop Router & Converting to IK2R Binary ---" -ForegroundColor Magenta
    $routerDir = Join-Path $ModelsDir "dynamic-loop-router"
    New-Item -ItemType Directory -Force -Path $routerDir | Out-Null
    Download-HfFile -Repo "kozhash/inkling2-dynamic-loop-router" -Filename "router_bundle.pt" -OutDir $routerDir

    $ptPath = Join-Path $routerDir "router_bundle.pt"
    $binPath = Join-Path $ModelsDir "ik2_loop_router.bin"
    $convScript = Join-Path $RepoRoot "tools\calibrate_loop_exit.py"
    Write-Host "[CONVERT] Converting $ptPath -> $binPath ..." -ForegroundColor Cyan
    & $py $convScript --convert-pt $ptPath --out-bin $binPath
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Conversion requires PyTorch (pip install torch --index-url https://download.pytorch.org/whl/cpu). Run again after installing torch."
    } else {
        Write-Host "[OK] Binary router ready at $binPath" -ForegroundColor Green
    }
    Write-Host "`n[NOTE] VarLoop-Ultra requires a variable-loop-trained checkpoint (thinkingmachines/TML-d24-varloop-research)." -ForegroundColor Yellow
    Write-Host "       Quantize TML-d24-varloop-research to GGUF (IQ2_S / Base-6GB-Turbo) and place it at:" -ForegroundColor Yellow
    Write-Host "       $ModelsDir\TML-d24-varloop-research-IQ2_S.gguf" -ForegroundColor Yellow
}

Write-Host "`n[DONE] Models ready in $ModelsDir" -ForegroundColor Green
