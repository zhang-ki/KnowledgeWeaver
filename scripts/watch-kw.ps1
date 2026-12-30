# Run in a dedicated PowerShell session. stop-kw.ps1 requests a clean exit.
[CmdletBinding()]
param([string]$KwSourceDir = "")
$ErrorActionPreference = "Stop"
$run = Join-Path $PSScriptRoot "../.kw/run"
$state = Join-Path $run "kw-pids.json"
$start = Join-Path $PSScriptRoot "start-kw.ps1"
$mutex = [Threading.Mutex]::new($false, "Local\KnowledgeWeaverMonitor")
try { $owned = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $owned = $true }
if (-not $owned) { $mutex.Dispose(); throw "KW monitor already running" }
try {
    & $start -KwSourceDir $KwSourceDir -WithMqBridge -SkipDockerLaunch
    $failures = 0
    while ($true) {
        Start-Sleep -Seconds 10
        if (-not (Test-Path -LiteralPath $state)) { break }
        try { $info = Get-Content -LiteralPath $state -Raw | ConvertFrom-Json } catch { continue }
        if ($info.stopped_at) { break }
        $missing = @("api_pid","ui_pid","bridge_pid","llama_embed_pid","llama_rerank_pid") |
            Where-Object { $info.$_ -and -not (Get-Process -Id $info.$_ -ErrorAction SilentlyContinue) }
        if (-not $missing) { $failures = 0; continue }
        $failures++
        if ($failures -lt 2) { continue }
        if ($failures -gt 5) { throw "Repeated failures restarting $missing" }
        Write-Warning "Restarting missing KW processes: $missing"
        try { & $start -KwSourceDir $KwSourceDir -WithMqBridge -SkipDockerLaunch }
        catch { Write-Warning $_.Exception.Message }
    }
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
