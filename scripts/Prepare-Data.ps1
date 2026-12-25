param(
    [string]$RawDataPath,
    [string]$OutputPath,
    [switch]$DownloadAuthorRelease,
    [switch]$AcceptTerms,
    [switch]$Validate
)
. "$PSScriptRoot/Common.ps1"
$raw = if ($RawDataPath) { Resolve-CallerPath $RawDataPath } else { Join-Path $ProjectRoot 'data/raw' }
$out = if ($OutputPath) { Resolve-CallerPath $OutputPath } else { Join-Path $ProjectRoot 'data/subset' }
if ($DownloadAuthorRelease) {
    if (-not $AcceptTerms) { throw 'Review the CrowdHuman terms and use -AcceptTerms.' }
    Invoke-Python -Arguments @('-m','src.data.acquire','--accept-terms','--raw',$raw,'--output',$out)
} else {
    $arguments = @('-m','src.data.prepare','--raw',$raw,'--output',$out)
    if ($Validate) { $arguments += '--validate' }
    Invoke-Python -Arguments $arguments
}
