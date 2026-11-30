# One-click setup + run (Windows PowerShell). Usage:  .\run_windows.ps1
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -W ignore -m ml.ensure
Write-Host "Open http://localhost:8000"
uvicorn backend.app.main:app --reload --port 8000
