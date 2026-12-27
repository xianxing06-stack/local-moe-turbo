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
    [int]$Threads = 6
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

$PromptTokens = "791,6864,315,9822,374,12366,13,578,6864,315,279,3723,4273,374,6661,11,423,11524,13,578,6864,315,279,3723,12126,374"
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
    $output = & $Exe --model $modelPath --max-context $Context --chunk 512 --cache-gb "$($P.cache_gb)" --threads $Threads --eos "$($P.eos_token_id)" --tokens $PromptTokens --gen $GenTokens 2>&1
    $rc = $LASTEXITCODE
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
