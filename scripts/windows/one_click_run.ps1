<#
.SYNOPSIS
    Zero-setup 1-click Windows launcher for Local MoE Turbo (Qwen4-35B-A3B, Gemma 4 26B-A4B & Inkling-2-Mini-Base).
.DESCRIPTION
    Works inside a prebuilt portable bundle as well as a local source checkout:
      1. Checks free VRAM & system RAM headroom.
      2. Offers a simple 1-key menu for Qwen4-35B-A3B, Gemma 4 26B-A4B (IT + MTP / Base), and Inkling-2-Mini-Base.
      3. Auto-downloads missing quantized models (resumable) on first run.
#>
[CmdletBinding()]
param(
    [string]$Profile = "",
    [ValidateSet("", "server", "cli", "bench")]
    [string]$Action = "",
    [int]$Port = 8080,
    [int]$Context = 0,
    [int]$Threads = 8,
    [switch]$MmapHost
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  Local MoE Turbo (Qwen4-35B-A3B / Gemma 4 26B-A4B / Inkling-2)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

# 1. Pre-flight GPU & RAM check
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpuCsv = (& nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader | Select-Object -First 1).Trim()
    $freeMib = [int]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1).Trim())
    Write-Host "[GPU] $gpuCsv" -ForegroundColor Green
    if ($freeMib -lt 4600) {
        Write-Host "[TIP] Free VRAM is $freeMib MiB (< 4,600 MiB). Close heavy GPU apps/tabs or assign browser to iGPU in Windows Graphics Settings." -ForegroundColor Yellow
    }
} else {
    Write-Warning "nvidia-smi not found. Make sure an NVIDIA GPU driver is installed."
}
$osMem = Get-CimInstance Win32_OperatingSystem
$freeRamGb = [math]::Round($osMem.FreePhysicalMemory / 1MB, 2)
$totRamGb = [math]::Round($osMem.TotalVisibleMemorySize / 1MB, 2)
Write-Host "[RAM] Free: $freeRamGb GiB / Total: $totRamGb GiB" -ForegroundColor Green
if ($freeRamGb -lt 9.5) {
    Write-Host "[TIP] Free RAM is under 9.5 GiB; auto-enabling IK2_HOST=mmap for Inkling-2 to avoid Windows pagefile thrashing." -ForegroundColor Yellow
    $MmapHost = $true
}

# 2. Interactive mode picker when double-clicked with no arguments
$gemmaMode = ""
$qwen4Mode = ""
if (-not $Profile -and -not $Action) {
    Write-Host ""
    Write-Host "Select mode (press Enter for [1] Recommended):" -ForegroundColor White
    Write-Host "  [1] Gemma 4 26B-A4B IT + MTP (Fast Chat, Thinking OFF) - Web UI http://127.0.0.1:8081" -ForegroundColor Green
    Write-Host "  [2] Gemma 4 26B-A4B IT + MTP (Chat, Thinking ON)       - Web UI http://127.0.0.1:8081" -ForegroundColor Cyan
    Write-Host "  [3] Gemma 4 26B-A4B Base (Raw /v1/completions)         - API    http://127.0.0.1:8082" -ForegroundColor White
    Write-Host "  [4] Qwen4 35B-A3B GSQ-RCO IQ3_XXS (Fast Chat, NoThink) - Web UI http://127.0.0.1:8081" -ForegroundColor Green
    Write-Host "  [5] Qwen4 35B-A3B GSQ-RCO IQ3_XXS (Chat, Thinking ON)  - Web UI http://127.0.0.1:8081" -ForegroundColor Cyan
    Write-Host "  [6] Qwen4 35B-A3B GSQ-RCO IQ2_S   (6GB/16GB Light)     - Web UI http://127.0.0.1:8081" -ForegroundColor White
    Write-Host "  [7] Inkling-2 Balanced Server (AD-IQ2_S, CA-TopK)      - API    http://127.0.0.1:$Port" -ForegroundColor Yellow
    Write-Host "  [8] Inkling-2 Turbo Server    (Max speed, CA-TopK)     - API    http://127.0.0.1:$Port" -ForegroundColor Yellow
    Write-Host "  [9] Inkling-2 Quick CLI Test  (128 tokens, balanced)" -ForegroundColor Gray
    Write-Host "  [10] Inkling-2 PC Benchmark   (Measure real tok/s)" -ForegroundColor Magenta
    $choice = (Read-Host "`nChoice [1-10, default=1]").Trim()
    switch ($choice) {
        "2"  { $gemmaMode = "it-think" }
        "3"  { $gemmaMode = "base" }
        "4"  { $qwen4Mode = "iq3-fast" }
        "5"  { $qwen4Mode = "iq3-think" }
        "6"  { $qwen4Mode = "iq2-fast" }
        "7"  { $Profile = "balanced"; $Action = "server" }
        "8"  { $Profile = "turbo";    $Action = "server" }
        "9"  { $Profile = "balanced"; $Action = "cli" }
        "10" { $Profile = "balanced"; $Action = "bench" }
        default { $gemmaMode = "it-fast" }
    }

    if ($Context -le 0 -and $Action -ne "bench") {
        $defaultCtx = 8192
        $ctxIn = (Read-Host "Context length (e.g. 4096, 8k, 16k, 32k, 64k; Enter=$defaultCtx)").Trim().ToLower()
        if (-not $ctxIn) {
            $Context = $defaultCtx
        } elseif ($ctxIn -match '^(\d+)k$') {
            $Context = [int]$Matches[1] * 1024
        } elseif ($ctxIn -match '^\d+$') {
            $Context = [int]$ctxIn
        } else {
            Write-Host "[WARN] Invalid context '$ctxIn', using default $defaultCtx." -ForegroundColor Yellow
            $Context = $defaultCtx
        }
        if ($Context -lt 512) { $Context = 512 }
    }
}

if ($Context -le 0) {
    $Context = 8192
}

if ($gemmaMode) {
    $gemmaLauncher = Join-Path $Root "scripts\windows\launch_gemma4_26b_a4b.ps1"
    switch ($gemmaMode) {
        "it-fast"  { & $gemmaLauncher -Variant it -UseMtp -NoThinking -Port 8081 -Context $Context }
        "it-think" { & $gemmaLauncher -Variant it -UseMtp -Port 8081 -Context $Context }
        "base"     { & $gemmaLauncher -Variant base -Port 8082 -Context $Context }
    }
    return
}

if ($qwen4Mode) {
    $qwen4Launcher = Join-Path $Root "scripts\windows\launch_qwen4_35b_a3b.ps1"
    switch ($qwen4Mode) {
        "iq3-fast"  { & $qwen4Launcher -Quant gsq-iq3_xxs -NoThinking -Port 8081 -Context $Context }
        "iq3-think" { & $qwen4Launcher -Quant gsq-iq3_xxs -Port 8081 -Context $Context }
        "iq2-fast"  { & $qwen4Launcher -Quant gsq-iq2_s   -NoThinking -Port 8081 -Context $Context }
    }
    return
}

if (-not $Profile) { $Profile = "balanced" }
if (-not $Action)  { $Action = "server" }

# 3. Detect portable bundle vs source tree for Inkling-2 (Mantissa)
$PyExe = @(
    (Join-Path $Root "python\python.exe"),
    (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }),
    (Get-Command py -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if (-not $PyExe) {
    throw "Python was not found. Use the prebuilt portable ZIP (includes embedded Python) or install Python 3.12."
}

$MantissaExe = @(
    (Join-Path $Root "bin\mantissa-ik2.exe"),
    (Join-Path $Root "engines\mantissa\build\mantissa-ik2.exe"),
    (Join-Path $Root "engines\mantissa\build\Release\mantissa-ik2.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $MantissaExe) {
    Write-Host "[INFO] Prebuilt mantissa-ik2.exe not found; running local build script..." -ForegroundColor Yellow
    & (Join-Path $Root "scripts\windows\setup_and_build.ps1") -Engine mantissa
    $MantissaExe = @(
        (Join-Path $Root "engines\mantissa\build\mantissa-ik2.exe"),
        (Join-Path $Root "engines\mantissa\build\Release\mantissa-ik2.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $MantissaExe) { throw "mantissa-ik2.exe not found." }

$MantissaDir = @(
    (Join-Path $Root "mantissa"),
    (Join-Path $Root "engines\mantissa")
) | Where-Object { Test-Path (Join-Path $_ "serve\server.py") } | Select-Object -First 1
if (-not $MantissaDir) { throw "Mantissa serve\server.py not found." }

$BinDir = Split-Path $MantissaExe -Parent
$env:PATH = "$BinDir;$env:PATH"

$ProfilesJson = Get-Content (Join-Path $Root "configs\profiles.json") -Raw | ConvertFrom-Json
$P = $ProfilesJson.profiles.$Profile
if (-not $P) { throw "Unknown profile: $Profile" }

# 4. Ensure model GGUF & tokenizer are present (resumable Hugging Face download)
$ModelsDir = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

$ModelPath = ""
if ($P.PSObject.Properties.Name -contains "preferred_custom_file") {
    $custom = Join-Path $ModelsDir $P.preferred_custom_file
    if (Test-Path $custom) { $ModelPath = $custom }
}
if (-not $ModelPath) {
    $ModelPath = Join-Path $ModelsDir $P.model_file
}

if (-not (Test-Path $ModelPath)) {
    Write-Host "`n[DOWNLOAD] Fetching $($P.model_file) ($($P.size_gib) GiB, resumable) from Hugging Face..." -ForegroundColor Cyan
    $dlCode = @"
from huggingface_hub import hf_hub_download
p = hf_hub_download(repo_id='$($P.model_repo)', filename='$($P.model_file)', local_dir=r'$ModelsDir')
print('[OK] Model ready:', p)
"@
    & $PyExe -c $dlCode
    if ($LASTEXITCODE -ne 0) { throw "Model download failed." }
}

$TokDir = Join-Path $MantissaDir "ik2\tokenizer"
if (-not (Test-Path (Join-Path $TokDir "vocab.json"))) {
    Write-Host "[TOKENIZER] Extracting Mantissa Inkling-2 tokenizer from GGUF..." -ForegroundColor Cyan
    $tokScript = Join-Path $MantissaDir "tools\strata_tokenizer.py"
    $tplPath = Join-Path $MantissaDir "tools\ik2\chat_template.jinja"
    $tokArgs = @($tokScript, "--gguf", $ModelPath, "--out", (Join-Path $MantissaDir "ik2"))
    if (Test-Path $tplPath) { $tokArgs += @("--chat-template", $tplPath) }
    & $PyExe @tokArgs
    if ($LASTEXITCODE -ne 0) { throw "Tokenizer extraction failed." }
}

# 5. Apply calibrated IK2_* environment variables
$envMap = @{}
foreach ($prop in $P.mantissa_env.PSObject.Properties) {
    $val = [string]$prop.Value
    if ($prop.Name -eq "IK2_LOOP_ROUTER" -and -not [System.IO.Path]::IsPathRooted($val)) {
        $val = Join-Path $Root $val
    }
    $envMap[$prop.Name] = $val
    [Environment]::SetEnvironmentVariable($prop.Name, $val, "Process")
}
if ($MmapHost) {
    $envMap["IK2_HOST"] = "mmap"
    [Environment]::SetEnvironmentVariable("IK2_HOST", "mmap", "Process")
}

$cacheGb = [string]$P.cache_gb
$eos = [string]$P.eos_token_id
$MantissaToolsDir = Join-Path $MantissaDir "tools"

if ($Action -eq "server") {
    $runtimeCfg = Join-Path $Root "configs\.runtime_mantissa_$Profile.json"
    $cfgObj = [ordered]@{
        exe        = $MantissaExe
        args       = @(
            "--model", $ModelPath,
            "--max-context", "$Context",
            "--chunk", "512",
            "--cache-gb", $cacheGb,
            "--threads", "$Threads",
            "--eos", $eos
        )
        env        = $envMap
        tokenizer  = $TokDir
        model_name = "inkling-2-mini-base"
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding $false
    [System.IO.File]::WriteAllText($runtimeCfg, ($cfgObj | ConvertTo-Json -Depth 5), $utf8NoBom)

    $curlHint = '    curl.exe -s http://127.0.0.1:' + $Port + '/v1/completions -H "Content-Type: application/json" -d "{\"prompt\":\"The capital of France is\",\"max_tokens\":64}"'
    Write-Host "`n======================================================================" -ForegroundColor Green
    Write-Host "  Starting OpenAI /v1/completions Server on http://127.0.0.1:$Port/v1" -ForegroundColor Green
    Write-Host "  Profile : $Profile | Model: $(Split-Path $ModelPath -Leaf)" -ForegroundColor White
    Write-Host "  Test in another terminal:" -ForegroundColor Yellow
    Write-Host $curlHint -ForegroundColor Gray
    Write-Host "======================================================================`n" -ForegroundColor Green

    & $PyExe (Join-Path $MantissaDir "serve\server.py") --engine mantissa --config $runtimeCfg --host 127.0.0.1 --port $Port
} elseif ($Action -eq "cli") {
    $userPrompt = Read-Host "`nEnter base-model prompt (Enter for default)"
    if (-not $userPrompt) { $userPrompt = "The capital of France is" }
    $enc = & $PyExe -c "import sys; sys.path.insert(0, r'$MantissaToolsDir'); import strata_tokenizer as ST; t = ST.Tokenizer.from_dir(r'$TokDir'); print(','.join(map(str, t.encode(sys.argv[1], parse_special=False))))" $userPrompt
    if ($LASTEXITCODE -ne 0 -or -not $enc) { throw "Failed to tokenize prompt." }
    Write-Host "`n[CLI] Generating 128 tokens with $Profile..." -ForegroundColor Cyan
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $MantissaExe --model $ModelPath --max-context $Context --chunk 512 --cache-gb $cacheGb --threads $Threads --eos $eos --tokens ($enc.Trim()) --gen 128
    $ErrorActionPreference = $prevEap
    Read-Host "`nPress Enter to exit"
} else {
    Write-Host "`n[BENCH] Running Inkling-2 benchmark (128 tokens, profile=$Profile)..." -ForegroundColor Magenta
    $benchTokens = "371,151574,149879,150431,152612,809,11,153834,149910,167571,171493,149881,220,70070,20,11,160243,170127,149935,149891,149878,151765,11,150022,149891,149878,181428,149879,150527,34184,1739,156020,149910,151121,149880,150905,13,151373,149879,150114,150230,184226,163376,149884"
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $MantissaExe --model $ModelPath --max-context 4096 --chunk 512 --cache-gb $cacheGb --threads $Threads --eos $eos --tokens $benchTokens --gen 128
    $ErrorActionPreference = $prevEap
    Read-Host "`nPress Enter to exit"
}
