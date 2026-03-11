$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvDir = Join-Path $root ".venv"
$venvPython = Join-Path $venvDir "Scripts\\python.exe"
$requirements = Join-Path $root "requirements.txt"
$kernelName = "hf-utils-orpheus-finetune-inference-optimized"
$kernelDisplayName = "Python (orpheus-finetune-inference-optimized)"

if (-not (Test-Path $venvPython)) {
    python -m venv $venvDir
}

& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r $requirements
& $venvPython -m ipykernel install --user --name $kernelName --display-name $kernelDisplayName
