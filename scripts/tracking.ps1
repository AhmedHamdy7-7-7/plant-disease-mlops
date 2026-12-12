param([ValidateSet('start','stop','status')] [string]$Action='status')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:MLFLOW_DISABLE_AGENT_HINT='1'
$env:MLFLOW_DISABLE_TELEMETRY='true'
$env:DO_NOT_TRACK='1'
$health = 'http://127.0.0.1:5000/health'
$record = 'tmp/tracking.json'
New-Item -ItemType Directory -Force tmp | Out-Null
if ($Action -eq 'stop') {
    $info = Get-Content $record -Raw | ConvertFrom-Json
    $proc = Get-Process -Id $info.id
    if ($proc.StartTime.ToUniversalTime().Ticks.ToString() -ne $info.started) {
        throw 'Recorded PID was reused. Refusing to stop.'
    }
    taskkill.exe /PID $proc.Id /T /F
    exit $LASTEXITCODE
}
if ($Action -eq 'start') {
    if (Get-NetTCPConnection -State Listen -LocalPort 5000 -ErrorAction SilentlyContinue) {
        throw 'Port 5000 already in use. Check status.'
    }
    $proc = Start-Process -WindowStyle Hidden -PassThru -FilePath '.venv/Scripts/python.exe' -ArgumentList '-m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts' -RedirectStandardOutput 'tmp/server.log' -RedirectStandardError 'tmp/server-errors.log'
    @{id=$proc.Id; started=$proc.StartTime.ToUniversalTime().Ticks.ToString()} | ConvertTo-Json | Set-Content $record
    for ($i=0; $i -lt 90; $i++) {
        if ($proc.HasExited) {Get-Content tmp/server-errors.log -Tail 20; throw 'Server exited'}
        try {if ((Invoke-WebRequest $health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) {break}} catch {Start-Sleep -Seconds 1}
    }
}
(Invoke-WebRequest $health -UseBasicParsing -TimeoutSec 5).Content
