param(
    [Parameter(Mandatory)][ValidateSet('val','test')][string]$Split,
    [Parameter(Mandatory)][string]$Weights,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$Experiment = 'E01',
    [string]$Device = 'cpu',
    [string]$DataPath,
    [string]$LockPath
)
. "$PSScriptRoot/Common.ps1"
$arguments = @('-m','src.evaluation.evaluate','--split',$Split,'--weights',(Resolve-CallerPath $Weights),
    '--output',(Resolve-CallerPath $OutputPath),'--device',$Device,'--experiment',$Experiment)
if ($DataPath) { $arguments += @('--root',(Resolve-CallerPath $DataPath)) }
if ($LockPath) { $arguments += @('--lock',(Resolve-CallerPath $LockPath)) }
Invoke-Python -Arguments $arguments
