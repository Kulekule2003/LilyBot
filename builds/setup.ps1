$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$vulkanPython = Join-Path $PSScriptRoot "vulkan\.venv\Scripts\python.exe"
$vulkanWheelIndex = "https://abetlen.github.io/llama-cpp-python/whl/vulkan"
$vulkanReadyMarker = Join-Path $PSScriptRoot "vulkan\.ready"

if (Test-Path $vulkanReadyMarker) {
    Remove-Item $vulkanReadyMarker
}

function Invoke-CheckedCommand {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Executable $Arguments"
    }
}

if (-not (Test-Path $vulkanPython)) {
    Invoke-CheckedCommand "py" @("-3.9", "-m", "venv", (Join-Path $PSScriptRoot "vulkan\.venv"))
}

Push-Location $repoRoot
try {
    Write-Host "Installing Vulkan build..."
    Invoke-CheckedCommand $vulkanPython @("-m", "pip", "install", "--upgrade", "pip")
    Invoke-CheckedCommand $vulkanPython @("-m", "pip", "install", "-r", "requirements-vulkan.txt")
    Invoke-CheckedCommand $vulkanPython @("-m", "pip", "uninstall", "-y", "llama-cpp-python")
    $previousCmakeArgs = $env:CMAKE_ARGS
    try {
        $env:CMAKE_ARGS = "-DGGML_VULKAN=on"
        Invoke-CheckedCommand $vulkanPython @(
            "-m", "pip", "install",
            "--no-cache-dir",
            "--index-url", $vulkanWheelIndex,
            "--extra-index-url", "https://pypi.org/simple",
            "llama-cpp-python"
        )
    }
    finally {
        $env:CMAKE_ARGS = $previousCmakeArgs
    }
    Invoke-CheckedCommand $vulkanPython @(
        "-c",
        "import llama_cpp; assert llama_cpp.llama_supports_gpu_offload(), 'Vulkan GPU offload is unavailable in this build'"
    )
    Set-Content -Path $vulkanReadyMarker -Value "Vulkan llama-cpp-python installed"
}
finally {
    Pop-Location
}

Write-Host "Vulkan build is installed. Start Lily with: .\builds\run.ps1"
