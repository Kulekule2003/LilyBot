param(
    [ValidateSet("cpu", "vulkan")]
    [string]$Build = "cpu"
)

$python = Join-Path $PSScriptRoot "$Build\.venv\Scripts\python.exe"
$repoRoot = Split-Path -Parent $PSScriptRoot

if ($Build -eq "cpu") {
    & py -3.9 (Join-Path $repoRoot "qt_ui.py") --build cpu
    exit $LASTEXITCODE
}

if (-not (Test-Path $python)) {
    throw "The $Build environment is missing. Run .\builds\setup.ps1 first."
}
if ($Build -eq "vulkan" -and -not (Test-Path (Join-Path $PSScriptRoot "vulkan\.ready"))) {
    throw "The Vulkan backend is not ready. Run .\builds\setup.ps1 first."
}

& $python (Join-Path $repoRoot "qt_ui.py") --build $Build
exit $LASTEXITCODE
