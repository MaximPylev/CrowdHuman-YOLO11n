param(
    [ValidateSet('E02')][string]$Experiment = 'E02',
    [string]$Device = 'cpu',
    [string]$DataPath,
    [int]$Batch = 0,
    [switch]$Smoke,
    [switch]$Resume,
    [switch]$NoAmp
)
. "$PSScriptRoot/Common.ps1"
$id = if ($Smoke) { 'smoke' } else { $Experiment }
$arguments = @('-m','src.train','--output',"runs/$id",'--device',$Device)
if ($DataPath) { $arguments += @('--root',(Resolve-CallerPath $DataPath)) }
if ($Batch -gt 0) { $arguments += @('--batch',"$Batch") }
if ($Smoke) { $arguments += '--smoke' }
if ($Resume) { $arguments += '--resume' }
if ($NoAmp) { $arguments += '--no-amp' }
Invoke-Python -Arguments $arguments
