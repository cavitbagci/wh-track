# wh-track.exe dosyasini yeniden uretir. Gerekli: uv (https://docs.astral.sh/uv/)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$venv = "$env:USERPROFILE\.wh-track\venv"       # short path: long ones break onnxruntime
$work = "$env:USERPROFILE\.wh-track\build"      # keep build litter out of OneDrive
if (-not (Test-Path "$venv\Scripts\python.exe")) { uv venv --python 3.12 $venv; if ($LASTEXITCODE) { exit 1 } }
uv pip install --link-mode=copy --python "$venv\Scripts\python.exe" -r requirements.txt
if ($LASTEXITCODE) { exit 1 }
& "$venv\Scripts\python.exe" -m PyInstaller --noconfirm --onefile --windowed --name wh-track `
    --icon "$PSScriptRoot\assets\wh-track.ico" --add-data "$PSScriptRoot\assets\wh-track.ico;assets" `
    --collect-binaries onnxruntime --exclude-module pytest --exclude-module sympy --exclude-module tkinter `
    --distpath $PSScriptRoot --workpath $work --specpath $work --paths $PSScriptRoot main.py
exit $LASTEXITCODE
