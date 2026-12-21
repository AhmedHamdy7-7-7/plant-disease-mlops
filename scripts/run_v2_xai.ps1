param([switch]$Smoke, [switch]$Cpu)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw "Missing project interpreter $python" }
$opts = @()
if ($Smoke) { $opts += '--smoke' }
if ($Cpu) { $opts += '--cpu' }
& $python -B -u -X utf8 (Join-Path $PSScriptRoot 'v2_xai.py') @opts
if ($LASTEXITCODE -ne 0) { throw "Stage 5 stopped. Resolve the reported issue and rerun to resume." }
