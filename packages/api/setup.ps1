$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvDir = Join-Path $root ".venv-cu124-clean"
$venvPython = Join-Path $venvDir "Scripts\\python.exe"
$requirements = Join-Path $root "requirements.txt"
$torchVersion = if ($env:TORCH_VERSION) { $env:TORCH_VERSION } else { "2.6.0+cu124" }
$pytorchIndexUrl = if ($env:PYTORCH_INDEX_URL) { $env:PYTORCH_INDEX_URL } else { "https://download.pytorch.org/whl/cu124" }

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

if (-not (Test-Path $venvPython)) {
    python -m venv $venvDir
}

try {
    & $venvPython -m pip --version | Out-Null
} catch {
    if (Test-Path $venvDir) {
        Remove-Item -Recurse -Force $venvDir
    }
    python -m venv $venvDir
}

Set-CleanTorchPath
& $venvPython -m pip install --upgrade pip
$installedTorchVersion = ""
try {
    $installedTorchVersion = (
        & $venvPython -c "import torch; version = getattr(torch, '__version__', ''); assert version, 'missing __version__'; print(version)"
    ).Trim()
} catch {
    $installedTorchVersion = ""
}

if ($installedTorchVersion -ne $torchVersion) {
    & $venvPython -m pip uninstall -y torch | Out-Null
    & $venvPython -m pip install --index-url $pytorchIndexUrl "torch==$torchVersion"
}

& $venvPython -m pip install -r $requirements
