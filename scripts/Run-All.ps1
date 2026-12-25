param(
    [Parameter(Mandatory)][ValidateSet('Smoke','Full')][string]$Mode,
    [string]$Device = 'cpu',
    [string]$DataPath,
    [int]$Batch = 0,
    [switch]$NoAmp
)
. "$PSScriptRoot/Common.ps1"
$dataset = if ($DataPath) { Resolve-CallerPath $DataPath } else { Join-Path $ProjectRoot 'data/subset' }
Push-Location $ProjectRoot
try {
    & "$PSScriptRoot/Run-Tests.ps1"
    & "$PSScriptRoot/Prepare-Data.ps1" -Validate -OutputPath $dataset
    $models = [ordered]@{E01='weights/yolo11n.pt'; E02='runs/E02/train/weights/best.pt'}
    if ($Mode -eq 'Full') {
        & "$PSScriptRoot/Evaluate.ps1" -Split val -Weights $models.E01 -OutputPath 'runs/E01/val' -LockPath 'runs/E01/val-lock.json' -Experiment E01 -Device $Device -DataPath $dataset
        Invoke-Python -Arguments @('-m','src.experiments','register')
    }
    $trainArgs = @{Device=$Device; Batch=$Batch; NoAmp=$NoAmp; DataPath=$dataset}
    $name = if ($Mode -eq 'Smoke') { 'smoke' } else { 'E02' }
    if ((Test-Path "runs/$name/train/weights/last.pt") -and -not (Test-Path "runs/$name/complete.json")) {
        $trainArgs.Resume = $true
    }
    & "$PSScriptRoot/Train.ps1" @trainArgs -Smoke:($Mode -eq 'Smoke')
    if ($Mode -eq 'Smoke') { return }
    & "$PSScriptRoot/Evaluate.ps1" -Split val -Weights $models.E02 -OutputPath 'runs/E02/val' -LockPath 'runs/E02/val-lock.json' -Experiment E02 -Device $Device -DataPath $dataset
    $m1 = Get-Content -Raw 'runs/E01/val/metrics.json' | ConvertFrom-Json
    $m2 = Get-Content -Raw 'runs/E02/val/metrics.json' | ConvertFrom-Json
    $choice = if ($m2.ap50 -ge $m1.ap50) { 'E02' } else { 'E01' }
    Invoke-Python -Arguments @('-m','src.experiments','select','--choice',$choice)
    foreach ($id in $models.Keys) {
        & "$PSScriptRoot/Evaluate.ps1" -Split test -Weights $models[$id] -OutputPath "runs/$id/test" -LockPath "runs/$id/val-lock.json" -Experiment $id -Device $Device -DataPath $dataset
    }
    Invoke-Python -Arguments @('-m','src.experiments','compare','--choice',$choice,'--root',$dataset)
    Invoke-Python -Arguments @('-m','src.infer','--source',(Join-Path $dataset 'manifests/subset.csv'),
        '--weights',$models[$choice],'--output','runs/final','--device',$Device,
        '--conf','0.25','--experiment',$choice,'--previews','18')
} finally { Pop-Location }
