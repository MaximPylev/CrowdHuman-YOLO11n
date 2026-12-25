. "$PSScriptRoot/Common.ps1"
$testRoot = Join-Path $ProjectRoot ('runs/pytest-' + [Guid]::NewGuid().ToString('N'))
Invoke-Python -Arguments @('-m','pytest','-q','-p','no:cacheprovider','--basetemp',$testRoot)
