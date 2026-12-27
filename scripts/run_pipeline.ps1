# Runs the full reproducible pipeline on Windows PowerShell.
param(
    [ValidateSet("thin", "full")]
    [string]$Scale = "thin",
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    throw ".env file missing. Copy .env.example to .env and set DB_PASSWORD."
}

# Load .env variables into current session
Get-Content ".env" | ForEach-Object {
    if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
    }
}

.\.venv\Scripts\python.exe -m data_generator.run --scale $Scale --seed $Seed
.\.venv\Scripts\dbt.exe build --project-dir dbt --profiles-dir dbt
.\.venv\Scripts\python.exe -m churn.train
.\.venv\Scripts\python.exe -m churn.score
.\.venv\Scripts\pytest.exe -v
