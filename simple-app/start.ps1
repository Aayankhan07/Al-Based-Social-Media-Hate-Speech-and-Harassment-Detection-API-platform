# Starts the Python checker and the web page, and stops both when you press Ctrl+C.
$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot "..\apps\api\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Python environment not found: $python (see README.md)" }

$checker = Start-Process $python -NoNewWindow -PassThru `
    -WorkingDirectory (Join-Path $PSScriptRoot "server") `
    -ArgumentList "-m uvicorn checker:create_app --factory --host 127.0.0.1 --port 8200 --no-access-log"
try {
    Set-Location (Join-Path $PSScriptRoot "web")
    if (-not (Test-Path "node_modules")) { npm.cmd ci }
    npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw "The web page could not be built." }

    Write-Host "Loading the models..."
    while ($true) {
        if ($checker.HasExited) { throw "The checker stopped. See the message above." }
        try { Invoke-RestMethod "http://127.0.0.1:8200/health" -TimeoutSec 2 | Out-Null; break }
        catch { Start-Sleep -Seconds 1 }
    }
    Write-Host "`nReady: open http://localhost:3200 (Ctrl+C to stop)`n"
    npx.cmd next start -H 127.0.0.1 -p 3200
}
finally {
    if (-not $checker.HasExited) { Stop-Process -Id $checker.Id -Force }
}
