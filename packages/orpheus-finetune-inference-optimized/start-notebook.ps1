$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$setupScript = Join-Path $root "setup.ps1"
$venvPython = Join-Path $root ".venv\\Scripts\\python.exe"
$notebook = Join-Path $root "Orpheus_0_1_Finetune_Inference_optimized.ipynb"

& $setupScript
& $venvPython -m jupyter lab $notebook
