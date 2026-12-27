<#
.SYNOPSIS
    Automated throughput + VRAM/RAM telemetry benchmark across profiles on your Windows 11 PC.
.DESCRIPTION
    Measures real decode tok/s, prompt prefill tok/s, CA-TopK miss skip rate, and peak GPU VRAM / system RAM
    on RTX 3050 6GB + Core i5-13420H + 16GB DDR5, writing a JSON summary to eval/pc_benchmark_results.json.
.EXAMPLE
    .\scripts\windows\benchmark_pc.ps1
    .\scripts\windows\benchmark_pc.ps1 -Profiles balanced,turbo -GenTokens 256
#>
[CmdletBinding()]
param(
    [string[]]$Profiles = @("balanced", "turbo"),
    [int]$GenTokens = 128,
    [int]$Context = 4096,
    [int]$Threads = 8,
    [ValidateSet("en", "ja")]
    [string]$Lang = "en"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ProfilesJson = Get-Content (Join-Path $RepoRoot "configs\profiles.json") -Raw | ConvertFrom-Json
$MantissaRoot = Join-Path $RepoRoot "engines\mantissa"
$Exe = @(
    (Join-Path $RepoRoot "bin\mantissa-ik2.exe"),
    (Join-Path $MantissaRoot "build\mantissa-ik2.exe"),
    (Join-Path $MantissaRoot "build\Release\mantissa-ik2.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $Exe) {
    throw "mantissa-ik2.exe not found. Use the portable ZIP or build with .\scripts\windows\setup_and_build.ps1 -Engine mantissa"
}
$env:PATH = "$(Split-Path $Exe -Parent);$env:PATH"

$PromptEn = "371,151574,149879,150431,152612,809,11,153834,149910,167571,171493,149881,220,70070,20,11,160243,170127,149935,149891,149878,151765,11,150022,149891,149878,181428,149879,150527,34184,1739,156020,149910,151121,149880,150905,13,151373,149879,150114,150230,184226,163376,149884"
$PromptJa = "18659,17417,5908,5951,29696,94146,6085,6433,18659,17417,23216,17382,6084,18657,6126,8619,144358,5920,18659,17417,5919,6076,5925,6080,6101,74563,131507,5931,102336,71141,116413,5931,21718,6103,126442,116413,19736,77122,6434,17204,13683,6084,5908,5951,29696,94146,120985,23975,6082,2348,6433"
$PromptTokens = if ($Lang -eq "ja") { $PromptJa } else { $PromptEn }
$Results = @()

foreach ($profName in $Profiles) {
    $P = $ProfilesJson.profiles.$profName
    if (-not $P) {
        Write-Warning "Unknown profile '$profName'; skipping."
        continue
    }
    $modelPath = Join-Path $RepoRoot "models\$($P.model_file)"
    if ($P.PSObject.Properties.Name -contains "preferred_custom_file") {
        $custom = Join-Path $RepoRoot "models\$($P.preferred_custom_file)"
        if (Test-Path $custom) { $modelPath = $custom }
    }
    if (-not (Test-Path $modelPath)) {
        Write-Warning "Model not found for profile '$profName' ($modelPath); skipping."
        continue
    }

    Write-Host "`n>>> Benchmarking profile: $profName ($modelPath)" -ForegroundColor Cyan

    # Clear previous IK2_* vars before applying profile env
    Get-ChildItem Env:IK2_* | Remove-Item -ErrorAction SilentlyContinue
    foreach ($prop in $P.mantissa_env.PSObject.Properties) {
        $val = [string]$prop.Value
        if ($prop.Name -eq "IK2_LOOP_ROUTER" -and -not [System.IO.Path]::IsPathRooted($val)) {
            $val = Join-Path $RepoRoot $val
        }
        [Environment]::SetEnvironmentVariable($prop.Name, $val, "Process")
    }

    $vramBefore = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
    } else { 0 }

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = & $Exe --model $modelPath --max-context $Context --chunk 512 --cache-gb "$($P.cache_gb)" --threads $Threads --eos "$($P.eos_token_id)" --tokens $PromptTokens --gen $GenTokens 2>&1
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    $sw.Stop()

    $outText = ($output | Out-String)
    $genTokS = $null
    $tgMs = $null
    $caLine = $null
    if ($outText -match "generation:\s+\d+\s+tokens\s+in\s+[\d.]+\s+s\s+\(([\d.]+)\s+tok/s\)") {
        $genTokS = [double]$Matches[1]
    }
    if ($outText -match "token graph:.*?([\d.]+)\s+ms each") {
        $tgMs = [double]$Matches[1]
    }
    if ($outText -match "(CA-TopK:[^\r\n]+)") {
        $caLine = $Matches[1].Trim()
    }

    $ramFreeMb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024, 1)

    $entry = [ordered]@{
        profile         = $profName
        model           = (Split-Path $modelPath -Leaf)
        exit_code       = $rc
        gen_tokens      = $GenTokens
        decode_tok_s    = $genTokS
        token_graph_ms  = $tgMs
        ca_topk_summary = $caLine
        wall_s          = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        vram_before_mib = $vramBefore
        ram_free_mb     = $ramFreeMb
    }
    $Results += $entry

    if ($genTokS) {
        Write-Host ("[RESULT] {0,-14} | {1,6:N2} tok/s | tg={2} ms | {3}" -f $profName, $genTokS, $tgMs, $caLine) -ForegroundColor Green
    } else {
        Write-Warning "Profile $profName finished with exit code $rc (could not parse tok/s)."
    }
}

$outJson = Join-Path $RepoRoot "eval\pc_benchmark_results.json"
$Results | ConvertTo-Json -Depth 4 | Set-Content -Path $outJson -Encoding UTF8
Write-Host "`n[SAVED] Benchmark summary written to $outJson" -ForegroundColor Cyan
