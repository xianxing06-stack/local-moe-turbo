<#
.SYNOPSIS
    One-command launcher for Inkling-2-Mini-Base on RTX 3050 Laptop 6GB + i5-13420H + 16GB RAM.
.PARAMETER Profile
    quality       : AD-IQ3_XXS, exact Top-8, 3-pass (~59 tok/s est., highest fidelity)
    balanced      : AD-IQ2_S, CA-TopK balanced (99.21% Top-1, KLD +0.006, ~65 tok/s est.) [Default]
    turbo         : Base-6GB-Turbo or AD-IQ2_S, CA-TopK fast (98.82% Top-1, ~67-76 tok/s est.)
    varloop-ultra : TML-d24-varloop-research + kozhash router + CA-TopK (~92-104 tok/s est.)
.PARAMETER Engine
    mantissa : Primary engine (mantissa-ik2-turbo with GPU+CPU AVX-VNNI hybrid + CUDA graph + /v1/completions)
    llamacpp : Secondary engine (llama.cpp-inkling-turbo)
.PARAMETER Mode
    server   : Starts OpenAI-compatible HTTP server exposing POST /v1/completions
    cli      : Runs single-shot CLI completion smoke test
.EXAMPLE
    .\scripts\windows\launch_inkling_base.ps1 -Profile balanced -Mode server -Port 8080
    .\scripts\windows\launch_inkling_base.ps1 -Profile turbo -Engine mantissa -Mode cli -Prompt "def quicksort(arr):"
#>
[CmdletBinding()]
param(
    [ValidateSet("quality", "balanced", "turbo", "varloop-ultra")]
    [string]$Profile = "balanced",
    [ValidateSet("mantissa", "llamacpp")]
    [string]$Engine = "mantissa",
    [ValidateSet("server", "cli")]
    [string]$Mode = "server",
    [int]$Port = 8080,
    [int]$Context = 0,
    [int]$Threads = 0,
    [string]$ModelPath = "",
    [string]$Prompt = "The capital of France is",
    [int]$MaxTokens = 128,
    [switch]$MmapHost
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ProfilesJson = Get-Content (Join-Path $RepoRoot "configs\profiles.json") -Raw | ConvertFrom-Json
$P = $ProfilesJson.profiles.$Profile

if ($Context -le 0) { $Context = [int]$P.default_context }
if ($Threads -le 0) { $Threads = [int]$P.default_threads }

# Resolve model GGUF path
if (-not $ModelPath) {
    $modelsDir = Join-Path $RepoRoot "models"
    if ($P.PSObject.Properties.Name -contains "preferred_custom_file") {
        $custom = Join-Path $modelsDir $P.preferred_custom_file
        if (Test-Path $custom) { $ModelPath = $custom }
    }
    if (-not $ModelPath) {
        $ModelPath = Join-Path $modelsDir $P.model_file
    }
}
if (-not (Test-Path $ModelPath)) {
    throw "Model file not found: $ModelPath`nRun .\scripts\windows\download_models.ps1 -Variant $Profile first (or pass -ModelPath)."
}

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Inkling-2-Mini-Base RTX 3050 6GB Turbo Launcher" -ForegroundColor Cyan
Write-Host "  Profile : $Profile ($($P.label))" -ForegroundColor White
Write-Host "  Engine  : $Engine | Mode: $Mode | Context: $Context | Threads: $Threads" -ForegroundColor White
Write-Host "  Model   : $ModelPath" -ForegroundColor White
Write-Host "================================================================" -ForegroundColor Cyan

# Check free VRAM warning (Windows DWM uses ~0.6-0.9 GiB if monitor is on dGPU)
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $freeMib = [int]((& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1).Trim())
    Write-Host "[GPU] Free VRAM before launch: $freeMib MiB" -ForegroundColor Green
    if ($freeMib -lt 4600) {
        Write-Warning "Free VRAM is below 4,600 MiB ($freeMib MiB). Close hardware-accelerated browsers/apps or route display through Intel iGPU (Optimus) for maximum expert cache slots!"
    }
}

function Find-Exe([string[]]$Candidates) {
    foreach ($c in $Candidates) {
        if (Test-Path $c) { return $c }
    }
    return $null
}

if ($Engine -eq "mantissa") {
    $mantissaRoot = @(
        (Join-Path $RepoRoot "mantissa"),
        (Join-Path $RepoRoot "engines\mantissa")
    ) | Where-Object { Test-Path (Join-Path $_ "serve\server.py") } | Select-Object -First 1
    if (-not $mantissaRoot) { throw "Mantissa serve\server.py not found." }
    $exe = Find-Exe @(
        (Join-Path $RepoRoot "bin\mantissa-ik2.exe"),
        (Join-Path $mantissaRoot "build\mantissa-ik2.exe"),
        (Join-Path $mantissaRoot "build\Release\mantissa-ik2.exe")
    )
    if (-not $exe) {
        throw "mantissa-ik2.exe not found. Use the portable ZIP or run .\scripts\windows\setup_and_build.ps1 -Engine mantissa first."
    }
    $env:PATH = "$(Split-Path $exe -Parent);$env:PATH"

    # Export tuned IK2_* env vars from profiles.json
    $envMap = @{}
    foreach ($prop in $P.mantissa_env.PSObject.Properties) {
        $val = [string]$prop.Value
        if ($prop.Name -eq "IK2_LOOP_ROUTER" -and -not [System.IO.Path]::IsPathRooted($val)) {
            $val = Join-Path $RepoRoot $val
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

    $py = @(
        (Join-Path $RepoRoot "python\python.exe"),
        (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }),
        (Get-Command py -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    $tokDir = Join-Path $mantissaRoot "ik2\tokenizer"
    if (-not (Test-Path (Join-Path $tokDir "vocab.json"))) {
        $tokScript = Join-Path $mantissaRoot "tools\strata_tokenizer.py"
        $tplPath = Join-Path $mantissaRoot "tools\ik2\chat_template.jinja"
        $tokArgs = @($tokScript, "--gguf", $ModelPath, "--out", (Join-Path $mantissaRoot "ik2"))
        if (Test-Path $tplPath) { $tokArgs += @("--chat-template", $tplPath) }
        & $py @tokArgs
    }

    if ($Mode -eq "server") {
        $runtimeCfgPath = Join-Path $RepoRoot "configs\.runtime_mantissa_$Profile.json"
        $cfgObj = [ordered]@{
            exe        = $exe
            args       = @(
                "--model", $ModelPath,
                "--max-context", "$Context",
                "--chunk", "512",
                "--cache-gb", $cacheGb,
                "--threads", "$Threads",
                "--eos", $eos
            )
            env        = $envMap
            tokenizer  = $tokDir
            model_name = "inkling-2-mini-base"
        }
        $utf8NoBom = New-Object System.Text.UTF8Encoding $false
        [System.IO.File]::WriteAllText($runtimeCfgPath, ($cfgObj | ConvertTo-Json -Depth 5), $utf8NoBom)

        Write-Host "`n[SERVE] Starting Mantissa OpenAI server on http://127.0.0.1:$Port/v1/completions" -ForegroundColor Green
        Write-Host "        Raw Base Completion endpoint: POST http://127.0.0.1:$Port/v1/completions" -ForegroundColor Yellow
        & $py (Join-Path $mantissaRoot "serve\server.py") --engine mantissa --config $runtimeCfgPath --host 127.0.0.1 --port $Port
    } else {
        Write-Host "`n[CLI] Running mantissa-ik2 CLI benchmark ($MaxTokens tokens)..." -ForegroundColor Green
        $tokIds = "791,6864,315,9822,374"
        if (Test-Path (Join-Path $tokDir "vocab.json")) {
            $toolsDir = Join-Path $mantissaRoot "tools"
            $enc = & $py -c "import sys; sys.path.insert(0, r'$toolsDir'); import strata_tokenizer as ST; t = ST.Tokenizer.from_dir(r'$tokDir'); print(','.join(map(str, t.encode(sys.argv[1], parse_special=False))))" $Prompt 2>$null
            if ($LASTEXITCODE -eq 0 -and $enc) { $tokIds = $enc.Trim() }
        }
        & $exe --model $ModelPath --max-context $Context --chunk 512 --cache-gb $cacheGb --threads $Threads --eos $eos --tokens $tokIds --gen $MaxTokens
    }
} else {
    # Track B: llama.cpp-inkling-turbo
    $bld = Join-Path $RepoRoot "build-llama-cuda"
    foreach ($prop in $P.llamacpp_env.PSObject.Properties) {
        [Environment]::SetEnvironmentVariable($prop.Name, [string]$prop.Value, "Process")
    }

    if ($Mode -eq "server") {
        $exe = Find-Exe @(
            (Join-Path $RepoRoot "bin\llama-server.exe"),
            (Join-Path $bld "bin\llama-server.exe"),
            (Join-Path $bld "bin\Release\llama-server.exe")
        )
        if (-not $exe) { throw "llama-server.exe not found. Use the portable ZIP or run .\scripts\windows\setup_and_build.ps1 -Engine llamacpp first." }
        Write-Host "`n[SERVE] Starting llama-server on http://127.0.0.1:$Port/v1/completions" -ForegroundColor Green
        & $exe -m $ModelPath -ngl 99 -c $Context -t $Threads --flash-attn on -ctk q8_0 -ctv q8_0 --no-repack --port $Port --host 127.0.0.1
    } else {
        $exe = Find-Exe @(
            (Join-Path $RepoRoot "bin\llama-completion.exe"),
            (Join-Path $bld "bin\llama-completion.exe"),
            (Join-Path $bld "bin\Release\llama-completion.exe")
        )
        if (-not $exe) { throw "llama-completion.exe not found. Use the portable ZIP or run .\scripts\windows\setup_and_build.ps1 -Engine llamacpp first." }
        Write-Host "`n[CLI] Running llama-completion ($MaxTokens tokens)..." -ForegroundColor Green
        & $exe -m $ModelPath -ngl 99 -c $Context -t $Threads --flash-attn on -ctk q8_0 -ctv q8_0 --no-repack --no-conversation --simple-io -p $Prompt -n $MaxTokens --temp 0
    }
}
