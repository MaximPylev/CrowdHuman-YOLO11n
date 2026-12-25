Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$ProjectPython = Join-Path $ProjectRoot '.venv/Scripts/python.exe'

function Invoke-Python {
    param([string[]]$Arguments)
    if (-not (Test-Path -LiteralPath $ProjectPython)) {
        throw 'Run scripts/Setup.ps1 first.'
    }
    Push-Location $ProjectRoot
    try {
        $env:YOLO_CONFIG_DIR = Join-Path $ProjectRoot 'runs/ultralytics'
        & $ProjectPython @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE." }
    } finally { Pop-Location }
}

function Resolve-CallerPath {
    param([string]$Path)
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}
