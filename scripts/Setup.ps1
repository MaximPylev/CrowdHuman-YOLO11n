param(
    [string]$Python = 'python',
    [string]$TorchIndex,
    [switch]$UseLock
)
. "$PSScriptRoot/Common.ps1"
Push-Location $ProjectRoot
try {
    if (-not (Test-Path $ProjectPython)) {
        & $Python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
    }
    if ($TorchIndex) {
        Invoke-Python -Arguments @('-m','pip','install','--index-url',$TorchIndex,'torch==2.8.0','torchvision==0.23.0')
    }
    $requirements = if ($UseLock) { 'requirements-lock.txt' } else { 'requirements.txt' }
    Invoke-Python -Arguments @('-m','pip','install','-r',$requirements)
    Invoke-Python -Arguments @('-m','pip','check')
    Invoke-Python -Arguments @('-m','src.environment')
} finally { Pop-Location }
