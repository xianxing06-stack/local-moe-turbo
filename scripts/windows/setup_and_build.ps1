<#
.SYNOPSIS
    Turnkey Windows 11 environment check and CUDA sm_86 + AVX-VNNI build script
    for Inkling-2-Mini-Base on RTX 3050 Laptop 6GB + Core i5-13420H + 16GB RAM.
.DESCRIPTION
    Builds both engines cleanly from the patched repositories in engines/:
      - Track A (Primary):   mantissa-ik2-turbo  (CUDA sm_86 IQ/Q2_0 MMA + AVX2/AVX-VNNI CPU lane + CA-TopK)
      - Track B (Secondary): llama.cpp-inkling-turbo (CUDA sm_86 + AVX-VNNI + CA-TopK + llama-quantize)
.EXAMPLE
    .\scripts\windows\setup_and_build.ps1
    .\scripts\windows\setup_and_build.ps1 -Engine mantissa -Jobs 8
#>
[CmdletBinding()]
param(
    [ValidateSet("all", "mantissa", "llamacpp")]
    [string]$Engine = "all",
    [string]$CudaArch = "86",
    [int]$Jobs = 0,
    [switch]$SkipPythonDeps
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if ($Jobs -le 0) {
    $Jobs = [Math]::Max(4, [Math]::Min(8, [Environment]::ProcessorCount))
}

function Write-Section([string]$Title) {
    Write-Host "`n================================================================" -ForegroundColor Cyan
    Write-Host "  $Title" -ForegroundColor Cyan
    Write-Host "================================================================" -ForegroundColor Cyan
}

function Import-VsDevEnv {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
        Write-Host "[OK] MSVC cl.exe already on PATH." -ForegroundColor Green
        return
    }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "Visual Studio Build Tools not found. Install Visual Studio 2022/2026 Build Tools with 'Desktop development with C++'."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "C++ x64 build tools missing in Visual Studio Installer."
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) {
        throw "vcvars64.bat not found at $vcvars"
    }
    Write-Host "[INFO] Loading MSVC x64 environment from: $vcvars" -ForegroundColor Yellow
    $cmdOut = cmd.exe /c "`"$vcvars`" >nul && set"
    foreach ($line in $cmdOut) {
        if ($line -match "^([^=]+)=(.*)$") {
            [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process")
        }
    }
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        throw "Failed to initialize cl.exe from vcvars64.bat."
    }
    Write-Host "[OK] MSVC x64 compiler initialized." -ForegroundColor Green
}

Write-Section "1. Hardware & Toolchain Pre-flight Check"

# Check NVIDIA GPU + Driver
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpuInfo = & nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
    Write-Host "[GPU] $gpuInfo" -ForegroundColor Green
} else {
    Write-Warning "nvidia-smi not found on PATH. Ensure latest NVIDIA GeForce Game Ready / Studio Driver is installed."
}

# Check CUDA Toolkit (nvcc)
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    $cudaCandidates = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
                      Sort-Object Name -Descending
    if ($cudaCandidates) {
        $cudaBin = Join-Path $cudaCandidates[0].FullName "bin"
        $env:PATH = "$cudaBin;$env:PATH"
        $env:CUDA_PATH = $cudaCandidates[0].FullName
    }
}
if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    throw "CUDA Toolkit (nvcc) not found. Install CUDA Toolkit 12.8+ from https://developer.nvidia.com/cuda-downloads"
}
$nvccVer = (& nvcc --version | Select-String "release").ToString().Trim()
Write-Host "[CUDA] $nvccVer (Target sm_$CudaArch)" -ForegroundColor Green

# Check CMake & Ninja
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "CMake not found. Install CMake 3.24+ (winget install Kitware.CMake)."
}
$useNinja = [bool](Get-Command ninja -ErrorAction SilentlyContinue)
$generator = if ($useNinja) { "Ninja" } else { "Visual Studio 17 2022" }
Write-Host "[CMAKE] $((& cmake --version | Select-Object -First 1)) | Generator: $generator" -ForegroundColor Green

Import-VsDevEnv

# Python runtime dependencies for Mantissa API server & Hugging Face downloader
if (-not $SkipPythonDeps) {
    Write-Section "2. Python Dependencies (Mantissa Server & HF Hub)"
    $py = if (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { "py" }
    & $py -m pip install --upgrade --quiet jinja2 regex huggingface_hub psutil
    Write-Host "[OK] Python packages ready (jinja2, regex, huggingface_hub, psutil)." -ForegroundColor Green
}

# Build Track A: mantissa-ik2-turbo
if ($Engine -eq "all" -or $Engine -eq "mantissa") {
    Write-Section "3. Building Track A: mantissa-ik2-turbo (CUDA sm_$CudaArch + AVX2/AVX-VNNI)"
    $srcDir = Join-Path $RepoRoot "engines\mantissa"
    $bldDir = Join-Path $srcDir "build"

    $cmakeArgs = @(
        "-S", $srcDir,
        "-B", $bldDir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch"
    )
    if ($useNinja) {
        $cmakeArgs += @("-G", "Ninja")
    } else {
        $cmakeArgs += @("-A", "x64")
    }

    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "Mantissa CMake configure failed." }

    & cmake --build $bldDir --config Release --target mantissa-ik2 ik2_cpu_test ik2_turbo_test -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw "Mantissa build failed." }

    # Run host unit tests immediately on the user's i5-13420H (validates AVX-VNNI dispatch!)
    $cpuTest = @(
        (Join-Path $bldDir "ik2_cpu_test.exe"),
        (Join-Path $bldDir "Release\ik2_cpu_test.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    $turboTest = @(
        (Join-Path $bldDir "ik2_turbo_test.exe"),
        (Join-Path $bldDir "Release\ik2_turbo_test.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1

    if ($turboTest) {
        Write-Host "[TEST] Running ik2_turbo_test..." -ForegroundColor Yellow
        & $turboTest
        if ($LASTEXITCODE -ne 0) { throw "ik2_turbo_test failed." }
    }
    if ($cpuTest) {
        Write-Host "[TEST] Running ik2_cpu_test bench 6 (checks AVX-VNNI + all 17 quant formats)..." -ForegroundColor Yellow
        & $cpuTest bench 6
        if ($LASTEXITCODE -ne 0) { throw "ik2_cpu_test failed." }
    }
    Write-Host "[OK] Track A (mantissa-ik2-turbo) built and verified!" -ForegroundColor Green
}

# Build Track B: llama.cpp-inkling-turbo
if ($Engine -eq "all" -or $Engine -eq "llamacpp") {
    Write-Section "4. Building Track B: llama.cpp-inkling-turbo (CUDA sm_$CudaArch + AVX-VNNI)"
    $srcDir = Join-Path $RepoRoot "engines\llama.cpp"
    $bldDir = Join-Path $RepoRoot "build-llama-cuda"

    $cmakeArgs = @(
        "-S", $srcDir,
        "-B", $bldDir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DGGML_AVX2=ON",
        "-DGGML_AVX_VNNI=ON",
        "-DGGML_FMA=ON",
        "-DGGML_F16C=ON",
        "-DGGML_CUDA_FA_ALL_QUANTS=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch",
        "-DLLAMA_BUILD_TESTS=OFF"
    )
    if ($useNinja) {
        $cmakeArgs += @("-G", "Ninja")
    } else {
        $cmakeArgs += @("-A", "x64")
    }

    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "llama.cpp CMake configure failed." }

    & cmake --build $bldDir --config Release --target llama-server llama-completion llama-bench llama-quantize llama-perplexity -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw "llama.cpp build failed." }

    Write-Host "[OK] Track B (llama.cpp-inkling-turbo) built!" -ForegroundColor Green
}

Write-Section "Build Complete!"
Write-Host "Next steps:" -ForegroundColor White
Write-Host "  1. Download model weights:  .\scripts\windows\download_models.ps1 -Variant balanced" -ForegroundColor Yellow
Write-Host "  2. Launch API server:       .\scripts\windows\launch_inkling_base.ps1 -Profile balanced -Mode server" -ForegroundColor Yellow
Write-Host "  3. Run local benchmark:     .\scripts\windows\benchmark_pc.ps1" -ForegroundColor Yellow
