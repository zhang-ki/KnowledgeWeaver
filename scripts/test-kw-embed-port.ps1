$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    (Join-Path $PSScriptRoot 'start-kw.ps1'), [ref]$tokens, [ref]$errors)
if ($errors) { throw $errors[0] }
foreach ($name in 'Get-KwManagedEmbedPort','Stop-KwPreviousEmbedding') {
    $node = $ast.Find({param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name}, $true)
    . ([scriptblock]::Create($node.Extent.Text))
}
$exe = 'D:\model\llama-server.exe'
$model = 'D:\model\embedding.gguf'
$line = '--host 127.0.0.1 --port 18638 --model "D:\model\embedding.gguf" --alias kw-acceptance-embedding --embedding'
$info = [pscustomobject]@{ExecutablePath=$exe;CommandLine=$line}
if ((Get-KwManagedEmbedPort $info $exe $model) -ne 18638) { throw 'port parse' }
foreach ($part in '127.0.0.1','kw-acceptance-embedding','embedding.gguf','--embedding','--port') {
    $info.CommandLine = $line.Replace($part,'invalid')
    if (Get-KwManagedEmbedPort $info $exe $model) { throw "unsafe match $part" }
}
$info.CommandLine = $line
if (Get-KwManagedEmbedPort $info 'D:\other.exe' $model) { throw 'foreign executable' }
$fake = [pscustomobject]@{ProcessName='llama-server';HasExited=$false}
$fake | Add-Member ScriptMethod Kill { $this.HasExited=$true }
$fake | Add-Member ScriptMethod WaitForExit { return $this.HasExited }
function Get-Process { $fake }
function Get-CimInstance { $info }
function Get-NetTCPConnection { [pscustomobject]@{OwningProcess=$ownerId} }
$ownerId = 456
Stop-KwPreviousEmbedding 123 18638 $exe $model
try { Stop-KwPreviousEmbedding 123 18639 $exe $model; throw 'ownership mismatch missed' }
catch { if ($_.Exception.Message -notlike 'Cannot verify*') { throw } }
if ($fake.HasExited) { throw 'unexpected stop' }
$ownerId = 123
Stop-KwPreviousEmbedding 123 18639 $exe $model
if (-not $fake.HasExited) { throw 'old listener not stopped' }
'PASS KW embedding ownership and port transition'
