# SmartAgri AI — One-click launcher (Windows PowerShell)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "Creating Python virtual environment..." -ForegroundColor Cyan
    $SysPy = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    if (Test-Path $SysPy) {
        & $SysPy -m venv .venv
    } else {
        python -m venv .venv
    }
    & $Py -m pip install --upgrade pip
    & $Py -m pip install -r requirements.txt
}

$ModelFile = Join-Path $Root "models\model.onnx"
if (-not (Test-Path $ModelFile)) {
    Write-Host "Downloading pretrained MobileNetV2 PlantVillage ONNX model..." -ForegroundColor Cyan
    & $Py scripts\setup_model.py
}

Write-Host ""
Write-Host "Starting SmartAgri AI at http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor DarkGray
& $Py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
