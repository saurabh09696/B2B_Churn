# M0 Setup script for Windows PowerShell (uses `python` directly since `py` launcher may not detect 3.12)
$ErrorActionPreference = "Stop"

Write-Host "==> Creating virtual environment (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

$venvPython = ".\.venv\Scripts\python.exe"
$venvPip = ".\.venv\Scripts\pip.exe"

Write-Host "==> Upgrading pip..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip

Write-Host "==> Installing pinned runtime dependencies (requirements.txt)..." -ForegroundColor Cyan
& $venvPip install -r requirements.txt

Write-Host "==> Installing dev dependencies (requirements-dev.txt)..." -ForegroundColor Cyan
& $venvPip install -r requirements-dev.txt

Write-Host "==> Installing b2b-churn package in editable mode..." -ForegroundColor Cyan
& $venvPip install --no-deps -e .

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "==> Created .env from .env.example. Edit .env with your PostgreSQL password!" -ForegroundColor Yellow
}

if (-not (Test-Path "dbt\profiles.yml")) {
    Copy-Item "configs\profiles.yml.example" "dbt\profiles.yml"
    Write-Host "==> Created dbt\profiles.yml from template." -ForegroundColor Yellow
}

Write-Host "==> Setup complete. Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
