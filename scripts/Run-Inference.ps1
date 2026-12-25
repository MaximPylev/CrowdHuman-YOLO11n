param(
    [Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Weights,
    [Parameter(Mandatory)][string]$OutputPath,
    [string]$Device = 'cpu',
    [ValidateSet('all','train','val','test')][string]$Split = 'all',
    [int]$ImageSize = 640,
    [int]$Batch = 1,
    [int]$Previews = 0
)
. "$PSScriptRoot/Common.ps1"
Invoke-Python -Arguments @('-m','src.infer','--source',(Resolve-CallerPath $Source),
    '--weights',(Resolve-CallerPath $Weights),'--output',(Resolve-CallerPath $OutputPath),
    '--split',$Split,'--device',$Device,'--batch',"$Batch",'--imgsz',"$ImageSize",'--previews',"$Previews")
