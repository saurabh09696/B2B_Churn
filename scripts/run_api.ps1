# Starts the FastAPI scoring service on Windows PowerShell.
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".env")) {
    throw ".env file missing. Copy .env.example to .env and set DB_PASSWORD."
}

Get-Content ".env" | ForEach-Object {
    if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
    }
}

.\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000 --reload
