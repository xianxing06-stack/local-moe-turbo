<#
.SYNOPSIS
    Local MoE Turbo launcher for Qwen4-35B-A3B family post-trained models (official, GSQ-RCO, Unsloth UD,
    or custom fine-tuned / abliterated GGUFs) on Windows 10/11 via llama.cpp (--moe-cache-fit).
.DESCRIPTION
    Supports Qwen4-35B-A3B (architecture: qwen4exp; 35B total / 3B active; 30 GatedDeltaNet + 10 sparse
    attention layers; built-in MTP block at blk.40; shared 10.73 GiB IQ4_NL per-layer n-gram Shard 2):
      - Automatically downloads missing Shard 1 and deduplicates Shard 2 (NTFS hard-link) across all quants
        and community post-trained derivatives (saves 10.73 GiB per additional model).
      - Uses llama.cpp --moe-cache-fit + --fit-target to auto-scale across 6GB / 8GB / 12GB / 24GB+ GPUs
        without WDDM VRAM spill (and auto-enables full GPU offload when the model fits in VRAM).
      - Defaults to q4_0 KV cache (compact on 10 sparse-attention layers; supports 8K-64K+ context cleanly).
.EXAMPLE
    .\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant gsq-iq3_xxs -NoThinking -Context 16384
    .\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant gsq-iq2_s -NoThinking
    .\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant custom -HfRepo SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF -HfFile Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
    .\scripts\windows\launch_qwen4_35b_a3b.ps1 -Quant custom -ModelPath D:\models\my-qwen4-finetune-00001-of-00002.gguf
#>
[CmdletBinding()]
param(
    [ValidateSet("gsq-iq3_xxs", "gsq-iq2_s", "gsq-iq3_s", "gsq-q4_k_s", "ud-iq2_s", "ud-iq2_m", "ud-iq3_xxs", "ud-iq4_xs", "ud-q4_k_s", "custom")]
    [string]$Quant = "gsq-iq3_xxs",
    [switch]$NoThinking,
    [ValidateSet("", "none", "low", "medium", "high")]
    [string]$ReasoningEffort = "",
    [switch]$UseMtp,
    [int]$DraftMax = 2,
    [switch]$UseVision,
    [int]$Port = 8081,
    [int]$Context = 8192,
    [int]$Parallel = 1,
    [ValidateSet("q4_0", "q8_0", "f16")]
    [string]$KvType = "q4_0",
    [int]$CacheRamMib = 512,
    [int]$FitMarginMib = 450,
    [int]$Threads = 8,
    [int]$Ubatch = 0,
    [int]$MoeCacheMib = 0,
    [double]$CpuShare = -1.0,
    [string]$ModelPath = "",
    [string]$HfRepo = "",
    [string]$HfFile = "",
    [string]$MmprojPath = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

if ($Context -lt 512) { throw "Context must be >= 512 (got $Context)." }

$PyExe = @(
    (Join-Path $Root "python\python.exe"),
    (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }),
    (Get-Command py -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

$LlamaServer = @(
    (Join-Path $Root "bin-llama-b13733\llama-server.exe"),
    (Join-Path $Root "bin\llama-server.exe"),
    (Join-Path $Root "engines\llama.cpp\build\bin\Release\llama-server.exe"),
    (Get-Command llama-server -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if (-not $LlamaServer -and -not $DryRun) {
    throw "llama-server.exe not found. Place official llama.cpp Windows CUDA binaries (b13733+) in $Root\bin\ or on PATH."
}
if ($LlamaServer) {
    $BinDir = Split-Path $LlamaServer -Parent
    $env:PATH = "$BinDir;$env:PATH"
}

$Q4Dir = Join-Path $Root "models\qwen4"
$SharedDir = Join-Path $Q4Dir "shared"
if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $Q4Dir | Out-Null
    New-Item -ItemType Directory -Force -Path $SharedDir | Out-Null
}

# Verified Qwen4-35B-A3B post-trained presets (all share identical 10.73 GiB IQ4_NL Shard 2)
$Presets = @{
    "gsq-iq3_xxs" = @{ Repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"; File = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"; Subdir = "GSQ-RCO-IQ3_XXS"; Size = "14.47 GiB (+10.73 GiB shared n-gram)" }
    "gsq-iq2_s"   = @{ Repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"; File = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";   Subdir = "GSQ-RCO-IQ2_S";   Size = "12.47 GiB (+10.73 GiB shared n-gram)" }
    "gsq-iq3_s"   = @{ Repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"; File = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf";   Subdir = "GSQ-RCO-IQ3_S";   Size = "15.47 GiB (+10.73 GiB shared n-gram)" }
    "gsq-q4_k_s"  = @{ Repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"; File = "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf";  Subdir = "GSQ-RCO-Q4_K_S";  Size = "19.49 GiB (+10.73 GiB shared n-gram)" }
    "ud-iq2_s"    = @{ Repo = "unsloth/Qwen4-35B-A3B-GGUF";             File = "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf";     Subdir = ""; Size = "13.06 GiB (+10.73 GiB shared n-gram)" }
    "ud-iq2_m"    = @{ Repo = "unsloth/Qwen4-35B-A3B-GGUF";             File = "UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf";     Subdir = ""; Size = "14.06 GiB (+10.73 GiB shared n-gram)" }
    "ud-iq3_xxs"  = @{ Repo = "unsloth/Qwen4-35B-A3B-GGUF";             File = "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"; Subdir = ""; Size = "16.03 GiB (+10.73 GiB shared n-gram)" }
    "ud-iq4_xs"   = @{ Repo = "unsloth/Qwen4-35B-A3B-GGUF";             File = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";   Subdir = ""; Size = "19.11 GiB (+10.73 GiB shared n-gram)" }
    "ud-q4_k_s"   = @{ Repo = "unsloth/Qwen4-35B-A3B-GGUF";             File = "UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf";   Subdir = ""; Size = "21.10 GiB (+10.73 GiB shared n-gram)" }
}

$SharedNgramRepo = "unsloth/Qwen4-35B-A3B-GGUF"
$SharedNgramFile = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
$SharedNgramPath = Join-Path $SharedDir "Qwen4-35B-A3B-ngram-IQ4_NL-00002-of-00002.gguf"

function Download-HfFile {
    param([string]$Repo, [string]$RemoteFile, [string]$LocalDir)
    if (-not $PyExe) { throw "Python not found to auto-download $Repo/$RemoteFile" }
    Write-Host "[DOWNLOAD] $Repo :: $RemoteFile" -ForegroundColor Cyan
    $pyCode = "import sys; from huggingface_hub import hf_hub_download; print('[OK] Ready:', hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], local_dir=sys.argv[3]))"
    & $PyExe -c $pyCode $Repo $RemoteFile $LocalDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $Repo/$RemoteFile" }
}

function Ensure-SharedShard2 {
    param([string]$Shard1Path)
    if ($Shard1Path -notmatch '^(.*)-00001-of-00002\.gguf$') { return }
    $shard2Path = "$($Matches[1])-00002-of-00002.gguf"
    if (Test-Path $shard2Path) { return }

    if ($DryRun) {
        Write-Host "[DRY-RUN] Would ensure shared Shard 2 -> $shard2Path" -ForegroundColor Yellow
        return
    }

    # Check if any existing 00002-of-00002.gguf is already cached under models\qwen4
    if (-not (Test-Path $SharedNgramPath)) {
        $existing = Get-ChildItem -Path $Q4Dir -Filter "*-00002-of-00002.gguf" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Length -eq 11520258240 } | Select-Object -First 1
        if ($existing) {
            $SharedNgramPath = $existing.FullName
        } else {
            Write-Host "[DOWNLOAD] Fetching shared Qwen4 IQ4_NL n-gram Shard 2 (10.73 GiB, downloaded once & hard-linked across all quants)..." -ForegroundColor Cyan
            Download-HfFile -Repo $SharedNgramRepo -RemoteFile $SharedNgramFile -LocalDir $SharedDir
            $dlPath = Join-Path $SharedDir ($SharedNgramFile -replace '/', '\')
            if ((Test-Path $dlPath) -and ($dlPath -ne $SharedNgramPath)) {
                Move-Item -Path $dlPath -Destination $SharedNgramPath -Force
            }
        }
    }

    $targetDir = Split-Path $shard2Path -Parent
    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
    Write-Host "[LINK] Hard-linking shared n-gram Shard 2 -> $(Split-Path $shard2Path -Leaf)" -ForegroundColor Green
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & fsutil hardlink create $shard2Path $SharedNgramPath *> $null
    $hlCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($hlCode -ne 0 -or -not (Test-Path $shard2Path)) {
        Write-Host "[COPY] Cross-volume link unavailable; copying Shard 2..." -ForegroundColor Yellow
        Copy-Item -Path $SharedNgramPath -Destination $shard2Path -Force
    }
}

# Resolve target Shard 1 model path
if ($ModelPath) {
    $Quant = "custom"
} elseif ($HfRepo -and $HfFile) {
    $Quant = "custom"
    $safeDir = Join-Path $Q4Dir ("custom\" + ($HfRepo -replace '[^A-Za-z0-9._-]', '_'))
    if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $safeDir | Out-Null }
    $ModelPath = Join-Path $safeDir ($HfFile -replace '/', '\')
    if (-not (Test-Path $ModelPath) -and -not $DryRun) {
        Download-HfFile -Repo $HfRepo -RemoteFile $HfFile -LocalDir $safeDir
    }
} else {
    if ($Quant -eq "custom") {
        throw "For -Quant custom, specify either -ModelPath <local-gguf> or both -HfRepo and -HfFile."
    }
    $preset = $Presets[$Quant]
    $targetDir = if ($preset.Subdir) { Join-Path $Q4Dir $preset.Subdir } else { $Q4Dir }
    if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $targetDir | Out-Null }
    $ModelPath = Join-Path $targetDir ($preset.File -replace '/', '\')
    if (-not (Test-Path $ModelPath) -and -not $DryRun) {
        Write-Host "[INFO] Preset '$Quant': $($preset.Size)" -ForegroundColor Cyan
        Download-HfFile -Repo $preset.Repo -RemoteFile $preset.File -LocalDir $targetDir
    }
}

if (-not $DryRun -and -not (Test-Path $ModelPath)) {
    throw "Model GGUF not found: $ModelPath"
}

# Ensure Shard 2 (10.73 GiB n-gram table) is linked beside Shard 1
Ensure-SharedShard2 -Shard1Path $ModelPath

# Optional Vision projector (mmproj-F16.gguf, 0.84 GiB)
if ($UseVision -and -not $MmprojPath) {
    $MmprojPath = Join-Path $Q4Dir "mmproj-F16.gguf"
    if (-not (Test-Path $MmprojPath) -and -not $DryRun) {
        Download-HfFile -Repo "unsloth/Qwen4-35B-A3B-GGUF" -RemoteFile "mmproj-F16.gguf" -LocalDir $Q4Dir
    }
}

# Detect live free VRAM (MiB) and free RAM (GiB)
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

# Build llama-server arguments
$args = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-ngl", "99",
    "-fa", "on",
    "-np", "$Parallel",
    "-t", "$Threads",
    "-c", "$Context",
    "-ctk", "$KvType",
    "-ctv", "$KvType",
    "--cache-ram", "$CacheRamMib",
    "--jinja"
)

if ($Ubatch -gt 0) {
    $args += @("-ub", "$Ubatch")
}

# Choose manual MoE cache vs llama.cpp built-in --moe-cache-fit (auto-scales 6GB -> 24GB+ VRAM)
$effCpuShare = $CpuShare
if ($MoeCacheMib -gt 0) {
    if ($effCpuShare -lt 0) { $effCpuShare = 0.35 }
    $args += @("-cmoe", "--moe-cache-mib", "$MoeCacheMib", "--moe-cache-cpu-share", "$effCpuShare")
    $offloadDesc = "manual --moe-cache-mib $MoeCacheMib --moe-cache-cpu-share $effCpuShare"
} else {
    $args += @("--fit", "on", "--fit-target", "$FitMarginMib", "--moe-cache-fit")
    if ($effCpuShare -lt 0) {
        if ($freeVramMib -gt 0 -and $freeVramMib -lt 6500) {
            # On 6GB VRAM cards, overlapping ~35% of misses on AVX2/AVX-VNNI CPU improves decode throughput
            $effCpuShare = 0.35
        } else {
            $effCpuShare = 0.0
        }
    }
    if ($effCpuShare -gt 0.0) {
        $args += @("--moe-cache-cpu-share", "$effCpuShare")
    }
    $offloadDesc = "--moe-cache-fit (margin=$FitMarginMib MiB, cpu-share=$effCpuShare)"
}

if ($UseMtp) {
    # Qwen4-35B-A3B carries its MTP block inside Shard 1 (blk.40) - no external -md file needed
    $args += @("--spec-type", "draft-mtp", "--spec-draft-n-max", "$DraftMax")
}

if ($UseVision -and $MmprojPath -and ($DryRun -or (Test-Path $MmprojPath))) {
    $args += @("--mmproj", $MmprojPath)
}

if ($NoThinking) {
    $args += @("--reasoning", "off")
} elseif ($ReasoningEffort) {
    $args += @("--reasoning-effort", $ReasoningEffort)
}

$thinkMode = "auto (pass -NoThinking to disable)"
if ($NoThinking) {
    $thinkMode = "off"
} elseif ($ReasoningEffort) {
    $thinkMode = "effort=$ReasoningEffort"
}
$mtpMode = if ($UseMtp) { "on (built-in blk.40, n_max=$DraftMax)" } else { "off (pass -UseMtp to enable)" }

Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  Local MoE Turbo - Qwen4-35B-A3B ($Quant) -> http://127.0.0.1:$Port" -ForegroundColor Green
Write-Host "  API   : http://127.0.0.1:$Port/v1  (Web UI: http://127.0.0.1:$Port)" -ForegroundColor White
Write-Host "  Model : $(Split-Path $ModelPath -Leaf)" -ForegroundColor White
Write-Host "  Config: -np $Parallel -c $Context -ctk/-ctv $KvType $offloadDesc" -ForegroundColor Gray
Write-Host "  Extra : --cache-ram $CacheRamMib | thinking=$thinkMode | mtp=$mtpMode" -ForegroundColor Gray
if ($freeVramMib -gt 0 -or $freeRamGib -gt 0) {
    Write-Host "  Host  : Free VRAM=$freeVramMib MiB | Free RAM=$freeRamGib GiB" -ForegroundColor Gray
}
if ($freeRamGib -gt 0 -and $freeRamGib -lt 10.0) {
    Write-Host "  [WARN] Free RAM ($freeRamGib GiB) < 10 GiB: Qwen4 experts (~9-13 GiB) will page from NVMe SSD if RAM is tight; close heavy apps/tabs for best speed." -ForegroundColor Yellow
}
Write-Host "======================================================================" -ForegroundColor Green

if ($DryRun) {
    Write-Host "[DRY-RUN] Command: $LlamaServer $($args -join ' ')" -ForegroundColor Yellow
    return
}

& $LlamaServer @args
