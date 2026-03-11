$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$setupScript = Join-Path $root "setup.ps1"
$venvPython = Join-Path $root ".venv-cu124-clean\\Scripts\\python.exe"

function Set-CleanTorchPath {
    $pathEntries = @($env:PATH -split ';' | Where-Object { $_ -and $_.Trim() })
    $filtered = @(
        $pathEntries | Where-Object {
            ($_ -notmatch 'NVIDIA GPU Computing Toolkit\\CUDA\\') -and
            ($_ -notmatch '\\CUDA\\v[\d\.]+\\bin') -and
            ($_ -notmatch '\\CUDA\\v[\d\.]+\\libnvvp')
        }
    )
    $env:PATH = [string]::Join(';', $filtered)
}

& $setupScript
Set-Location $root
Set-CleanTorchPath
& $venvPython -m uvicorn app.main:app --host 0.0.0.0 --port 8000
