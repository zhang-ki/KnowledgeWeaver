<#
.SYNOPSIS
  一键启动 KnowledgeWeaver 本地全套服务（统一入口，位于 D:\agent\KnowledgeWeaver\scripts）：
  自动拉起 Docker Desktop -> KW Postgres & Qdrant 容器 -> 本地向量模型 (Qwen3-Embedding:18638) -> 加载本地密钥（默认使用云端对话 API，默认不启动本地 4B 对话模型） -> 启动 FastAPI (8000) + Streamlit UI (8501) + RabbitMQ Bridge（若 KnowSphere RabbitMQ 运行中）。
.EXAMPLE
  D:\agent\KnowledgeWeaver\scripts\start-kw.ps1
  D:\agent\KnowledgeWeaver\scripts\start-kw.ps1 -Restart
  D:\agent\KnowledgeWeaver\scripts\start-kw.ps1 -WithLocalChatModel
  D:\agent\KnowledgeWeaver\scripts\start-kw.ps1 -ApiPort 18082 -UiPort 18502 -NoUi -WithMqBridge
#>
[CmdletBinding()]
param(
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501,
    [int]$LocalChatPort = 56337,
    [ValidateRange(1, 65535)][int]$LocalEmbedPort = 18638,
    [ValidateRange(1, 65535)][int]$LocalRerankPort = 18639,
    [ValidateRange(0, 65535)][int]$PostgresPort = 0,
    [ValidateRange(0, 65535)][int]$QdrantPort = 0,
    [string]$CorpusId = "",
    [string]$DatabaseName = "knowledgeweaver",
    [string]$DataDir = "",
    [string]$AllowedRoots = "",
    [string]$EmbeddingUrl = "",
    [string]$EmbeddingModel = "",
    [string]$RerankUrl = "",
    [string]$RerankModel = "",
    [string]$LocalChatUrl = "",
    [string]$LocalChatModel = "",
    [string]$PythonExe = "",
    [string]$KwSourceDir = "",
    [string]$KnowSphereDir = "D:\agent\KnowSphere",
    [switch]$NoUi,
    [switch]$NoMqBridge,
    [switch]$WithMqBridge,
    [switch]$WithLocalChatModel,
    [switch]$NoLocalReranker,
    [switch]$CpuOnly,
    [switch]$NoLocalModels,
    [switch]$Restart,
    [switch]$SkipDockerLaunch,
    [int]$WaitTimeoutSeconds = 120
)

$ErrorActionPreference = "Stop"
$KwHome = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DefaultKwHome = "D:\agent\KnowledgeWeaver"
$RunDir = Join-Path $KwHome ".kw\run"
$PidFile = Join-Path $RunDir "kw-pids.json"

function Read-DotEnvMap {
    param([string]$Path)
    $map = @{}
    if (-not (Test-Path $Path)) { return $map }
    foreach ($line in (Get-Content -Path $Path -Encoding UTF8)) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#")) { continue }
        $idx = $trimmed.IndexOf("=")
        if ($idx -lt 1) { continue }
        $k = $trimmed.Substring(0, $idx).Trim()
        $v = $trimmed.Substring($idx + 1).Trim()
        if (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'"))) {
            $v = $v.Substring(1, $v.Length - 2)
        }
        $map[$k] = $v
    }
    return $map
}

# The port routes local traffic and is not part of the embedding identity.
function Get-KwManagedEmbedPort {
    param($ProcessInfo, [string]$Executable, [string]$Model)
    if (-not $ProcessInfo -or $ProcessInfo.ExecutablePath -ine $Executable) { return }
    $line = $ProcessInfo.CommandLine
    if ($line -notmatch '(?:^|\s)--embedding(?:\s|$)' -or
        $line -notmatch '(?:^|\s)--alias\s+"?kw-acceptance-embedding"?(?:\s|$)' -or
        $line -notmatch ('(?:^|\s)--model\s+"?' + [regex]::Escape($Model) + '"?(?:\s|$)') -or
        $line -notmatch '(?:^|\s)--host\s+"?127\.0\.0\.1"?(?:\s|$)') { return }
    if ($line -match '(?:^|\s)--port\s+"?(\d{1,5})"?(?:\s|$)') { return [int]$Matches[1] }
}

function Stop-KwPreviousEmbedding {
    param([int]$ManagedId, [int]$NextPort, [string]$Executable, [string]$Model)
    if ($ManagedId -le 0) { return }
    $handle = Get-Process -Id $ManagedId -ErrorAction SilentlyContinue
    if (-not $handle -or $handle.ProcessName -ne 'llama-server') { return }
    $info = Get-CimInstance Win32_Process -Filter "ProcessId=$ManagedId"
    $port = Get-KwManagedEmbedPort $info $Executable $Model
    if (-not $port -or $port -eq $NextPort) { return }
    $listener = Get-NetTCPConnection -State Listen -LocalAddress 127.0.0.1 -LocalPort $port -ErrorAction SilentlyContinue
    if (-not $listener -or $listener.OwningProcess -ne $ManagedId) {
        throw "Cannot verify the previous KW embedding listener on port $port."
    }
    if (-not $handle.HasExited) {
        $handle.Kill()
        if (-not $handle.WaitForExit(10000)) { throw "KW embedding process did not exit." }
    }
    Write-Host "[KW] Released managed embedding port $port."
}

function Test-KwEmbeddingReady {
    param([int]$Port, [string]$Model)
    $url = "http://127.0.0.1:$Port/v1"
    try {
        $models = Invoke-RestMethod -Uri "$url/models" -TimeoutSec 3 -MaximumRedirection 0
        if (@($models.data.id) -cnotcontains $Model) { return $false }
        $body = @{ model = $Model; input = @("readiness") } | ConvertTo-Json -Compress
        $reply = Invoke-RestMethod -Uri "$url/embeddings" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 8 -MaximumRedirection 0
        $vector = $reply.data[0].embedding
        return ($vector -is [array] -and $vector.Length -gt 0 -and $vector[0] -is [ValueType])
    } catch { return $false }
}

function Test-KwRerankReady {
    param([int]$Port, [string]$Model)
    $url = "http://127.0.0.1:$Port/v1"
    try {
        $models = Invoke-RestMethod -Uri "$url/models" -TimeoutSec 3 -MaximumRedirection 0
        if (@($models.data.id) -cnotcontains $Model) { return $false }
        $body = @{ model = $Model; query = "readiness"; documents = @("readiness check"); top_n = 1 } | ConvertTo-Json -Compress
        $reply = Invoke-RestMethod -Uri "$url/rerank" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 8 -MaximumRedirection 0
        $first = $reply.results[0]
        return ($null -ne $first -and ($first.relevance_score -is [ValueType] -or $first.score -is [ValueType]))
    } catch { return $false }
}

function Assert-KwEmbeddingPortAvailable {
    param([int]$Port)
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
    try {
        $listener.ExclusiveAddressUse = $true
        $listener.Start()
    } catch {
        throw "[KW] 127.0.0.1:$Port 无法绑定。请释放端口或显式指定 -LocalEmbedPort。"
    } finally { $listener.Stop() }
}

function Test-TcpPort {
    param([string]$HostName = "127.0.0.1", [int]$Port, [int]$TimeoutMs = 300)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $ar = $client.BeginConnect($HostName, $Port, $null, $null)
        if ($ar.AsyncWaitHandle.WaitOne($TimeoutMs, $false) -and $client.Connected) {
            $client.EndConnect($ar)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

function Test-DockerEngineReady {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & docker info 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

function Ensure-DockerReady {
    param([int]$TimeoutSec, [bool]$SkipLaunch)
    if (Test-DockerEngineReady) {
        Write-Host "[KW] Docker 引擎已就绪。" -ForegroundColor Green
        return
    }
    if ($SkipLaunch) {
        throw "Docker 引擎未运行，请先启动 Docker Desktop 或移除 -SkipDockerLaunch。"
    }
    $candidates = @(
        "D:\Program Files\Docker\Docker\Docker Desktop.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\DockerDesktop\Docker Desktop.exe"),
        "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    )
    $dockerExe = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if (-not $dockerExe) {
        throw "未找到 Docker Desktop 可执行文件，请手动启动 Docker Desktop 后重试。"
    }
    Write-Host "[KW] 正在自动启动 Docker Desktop ..." -ForegroundColor Yellow
    Start-Process -FilePath $dockerExe
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        if (Test-DockerEngineReady) {
            Write-Host "[KW] Docker 引擎已就绪。" -ForegroundColor Green
            return
        }
    }
    throw "等待 Docker 引擎就绪超时（${TimeoutSec}s）。"
}

function Find-FirstExisting {
    param([string[]]$Paths)
    foreach ($p in $Paths) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

Write-Host "=== 一键启动 KnowledgeWeaver (KW) ===" -ForegroundColor Cyan

# 0. 自动解析 KW 代码目录（优先使用当前主目录；若主目录尚未合并 B08 代码，自动回退到 B08 联调工作区）
if (-not $KwSourceDir) {
    $sourceCandidates = @(
        $KwHome,
        "D:\codex\1190\KnowledgeWeaver"
    )
    foreach ($cand in $sourceCandidates) {
        if ((Test-Path (Join-Path $cand "src\knowledge_weaver\cli.py")) -and (Test-Path (Join-Path $cand "infra\compose.yaml"))) {
            $KwSourceDir = (Resolve-Path $cand).Path
            break
        }
    }
}
if (-not $KwSourceDir -or -not (Test-Path (Join-Path $KwSourceDir "src\knowledge_weaver\cli.py"))) {
    throw "未找到包含 src\knowledge_weaver\cli.py 的 KnowledgeWeaver 代码目录，请通过 -KwSourceDir 指定。"
}
$ComposeFile = Join-Path $KwSourceDir "infra\compose.yaml"
if (-not (Test-Path $ComposeFile)) {
    throw "未找到 KW compose 文件: $ComposeFile"
}
Write-Host "[KW] 运行主目录: $KwHome"
if ($KwSourceDir -ne $KwHome) {
    Write-Host "[KW] 代码工作区: $KwSourceDir（主目录合并 B08 分支后将自动切回主目录）"
}

if ($Restart) {
    $stopScript = Join-Path $PSScriptRoot "stop-kw.ps1"
    if (Test-Path $stopScript) {
        & $stopScript -KwSourceDir $KwSourceDir
    }
}

# 1. 自动定位 Python 虚拟环境
if (-not $PythonExe) {
    $PythonExe = Find-FirstExisting @(
        (Join-Path $KwHome ".venv\Scripts\python.exe"),
        (Join-Path $DefaultKwHome ".venv\Scripts\python.exe"),
        (Join-Path $KwSourceDir ".venv\Scripts\python.exe")
    )
    if (-not $PythonExe) {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($pyCmd) { $PythonExe = $pyCmd.Source }
    }
}
if (-not $PythonExe) {
    throw "未找到可用的 Python 环境，请通过 -PythonExe 指定或先创建 .venv。"
}
Write-Host "[KW] Python: $PythonExe"

# 2. 加载 compose.env 与可选 local.env（绝不打印敏感值）
$composeEnvFile = Find-FirstExisting @(
    (Join-Path $KwHome ".kw\secrets\compose.env"),
    (Join-Path $DefaultKwHome ".kw\secrets\compose.env"),
    (Join-Path $KwSourceDir ".kw\secrets\compose.env")
)
if (-not $composeEnvFile) {
    throw "未找到 .kw\secrets\compose.env（需包含 KW_POSTGRES_PASSWORD 与 KW_QDRANT_API_KEY）。"
}
$composeEnv = Read-DotEnvMap -Path $composeEnvFile
if (-not $composeEnv["KW_POSTGRES_PASSWORD"] -or -not $composeEnv["KW_QDRANT_API_KEY"]) {
    throw "$composeEnvFile 缺少 KW_POSTGRES_PASSWORD 或 KW_QDRANT_API_KEY。"
}

$localEnvFile = Find-FirstExisting @(
    (Join-Path $KwHome ".kw\secrets\local.env"),
    (Join-Path $DefaultKwHome ".kw\secrets\local.env"),
    (Join-Path $KwSourceDir ".kw\secrets\local.env")
)
$localEnv = if ($localEnvFile) { Read-DotEnvMap -Path $localEnvFile } else { @{} }
if ($localEnvFile) {
    Write-Host "[KW] 已加载本地扩展配置: $localEnvFile"
}

# 3. 启动 Docker Desktop 与 KW 数据容器 (默认 Postgres 55432 + Qdrant 56333，支持参数或环境变量覆盖)
$effectivePgPort = if ($PostgresPort -gt 0) {
    $PostgresPort
} elseif ($env:KW_POSTGRES_PORT -match '^\d+$' -and [int]$env:KW_POSTGRES_PORT -ge 1 -and [int]$env:KW_POSTGRES_PORT -le 65535) {
    [int]$env:KW_POSTGRES_PORT
} else {
    55432
}
$effectiveQdrantPort = if ($QdrantPort -gt 0) {
    $QdrantPort
} elseif ($env:KW_QDRANT_PORT -match '^\d+$' -and [int]$env:KW_QDRANT_PORT -ge 1 -and [int]$env:KW_QDRANT_PORT -le 65535) {
    [int]$env:KW_QDRANT_PORT
} else {
    56333
}
$env:KW_POSTGRES_PORT = "$effectivePgPort"
$env:KW_QDRANT_PORT = "$effectiveQdrantPort"

Ensure-DockerReady -TimeoutSec $WaitTimeoutSeconds -SkipLaunch:$SkipDockerLaunch

Write-Host "[KW] 正在启动 KW 数据容器 (postgres:$effectivePgPort, qdrant:$effectiveQdrantPort)..." -ForegroundColor Cyan
& docker compose --env-file $composeEnvFile -f $ComposeFile up -d
if ($LASTEXITCODE -ne 0) {
    throw "启动 KW Docker 容器失败，退出码: $LASTEXITCODE"
}

$deadline = (Get-Date).AddSeconds($WaitTimeoutSeconds)
Write-Host "[KW] 等待 KW PostgreSQL (127.0.0.1:$effectivePgPort) 与 Qdrant (127.0.0.1:$effectiveQdrantPort) 就绪..."
$dbReady = $false
$qdrantReady = $false
while ((Get-Date) -lt $deadline) {
    if (-not $dbReady) {
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & docker compose --env-file $composeEnvFile -f $ComposeFile exec -T postgres pg_isready -U kw -d knowledgeweaver 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $dbReady = $true }
        } finally {
            $ErrorActionPreference = $prevPref
        }
    }
    if (-not $qdrantReady) {
        if (Test-TcpPort -Port $effectiveQdrantPort) { $qdrantReady = $true }
    }
    if ($dbReady -and $qdrantReady) { break }
    Start-Sleep -Seconds 2
}
if (-not $dbReady -or -not $qdrantReady) {
    throw "KW 数据容器在 ${WaitTimeoutSeconds}s 内未就绪（dbReady=$dbReady, qdrantReady=$qdrantReady）。"
}
Write-Host "[KW] KW PostgreSQL 与 Qdrant 已就绪。" -ForegroundColor Green

# 4. 组装 KW 运行环境变量（自动建目录，杜绝 PathSafetyError）
foreach ($kv in $localEnv.GetEnumerator()) {
    if ($kv.Value -ne "") {
        Set-Item -Path ("Env:" + $kv.Key) -Value $kv.Value
    }
}

$encodedPgPass = [System.Uri]::EscapeDataString($composeEnv["KW_POSTGRES_PASSWORD"])
$env:PYTHONPATH = Join-Path $KwSourceDir "src"
$env:KW_DATABASE_URL = "postgresql://kw:$encodedPgPass@127.0.0.1:$effectivePgPort/$DatabaseName"
$env:KW_QDRANT_URL = "http://127.0.0.1:$effectiveQdrantPort"
$env:KW_QDRANT_API_KEY = $composeEnv["KW_QDRANT_API_KEY"]
$env:KW_API_URL = "http://127.0.0.1:$ApiPort"
if ($EmbeddingUrl) { $env:KW_EMBEDDING_BASE_URL = $EmbeddingUrl }
if ($EmbeddingModel) { $env:KW_EMBEDDING_MODEL = $EmbeddingModel }
if ($RerankUrl) { $env:KW_RERANK_BASE_URL = $RerankUrl }
if ($RerankModel) { $env:KW_RERANK_MODEL = $RerankModel }
if ($NoLocalReranker) { $env:KW_RERANK_ENABLED = "false" }
if ($LocalChatUrl) { $env:KW_LOCAL_CHAT_URL = $LocalChatUrl }
if ($LocalChatModel) { $env:KW_LOCAL_CHAT_MODEL = $LocalChatModel }

if ($DataDir) {
    $env:KW_DATA_DIR = $DataDir
} elseif (-not $env:KW_DATA_DIR) {
    $env:KW_DATA_DIR = Join-Path $KwHome ".kw\product_data"
}
New-Item -ItemType Directory -Path $env:KW_DATA_DIR -Force | Out-Null

$syncStagingDir = Join-Path $KwHome ".kw\ks_sync_staging"
New-Item -ItemType Directory -Path $syncStagingDir -Force | Out-Null
$env:KW_SYNC_STAGING_ROOT = $syncStagingDir
$env:KW_KS_SOURCE_MAP_PATH = Join-Path $syncStagingDir "ks_source_map.json"
if (-not $env:KW_MULTI_CORPUS) {
    $env:KW_MULTI_CORPUS = "true"
}
if (-not $env:KW_PDF_FAST_PAGE_THRESHOLD) {
    $env:KW_PDF_FAST_PAGE_THRESHOLD = "20"
}

if ($AllowedRoots) {
    $env:KW_ALLOWED_ROOTS = $AllowedRoots
} elseif (-not $env:KW_ALLOWED_ROOTS) {
    $env:KW_ALLOWED_ROOTS = Join-Path $KwHome "my_docs"
}
if (($env:KW_ALLOWED_ROOTS -split [System.IO.Path]::PathSeparator) -notcontains $syncStagingDir) {
    $env:KW_ALLOWED_ROOTS = "$($env:KW_ALLOWED_ROOTS)$([System.IO.Path]::PathSeparator)$syncStagingDir"
}
foreach ($rootItem in ($env:KW_ALLOWED_ROOTS -split [System.IO.Path]::PathSeparator)) {
    $trimmedRoot = $rootItem.Trim()
    if ($trimmedRoot) {
        New-Item -ItemType Directory -Path $trimmedRoot -Force | Out-Null
    }
}

if ($CorpusId) {
    $env:KW_CORPUS_ID = $CorpusId.Trim()
}

New-Item -ItemType Directory -Path $RunDir -Force | Out-Null

$pids = [ordered]@{
    started_at       = (Get-Date).ToString("o")
    kw_home          = $KwHome
    kw_source_dir    = $KwSourceDir
    api_port         = $ApiPort
    ui_port          = $UiPort
    llama_chat_pid   = $null
    llama_embed_pid  = $null
    llama_rerank_pid = $null
    api_pid          = $null
    ui_pid           = $null
    bridge_pid       = $null
}
if (Test-Path $PidFile) {
    try {
        $prev = Get-Content $PidFile -Raw | ConvertFrom-Json
        if ($prev.llama_chat_pid -and (Get-Process -Id $prev.llama_chat_pid -ErrorAction SilentlyContinue)) { $pids.llama_chat_pid = $prev.llama_chat_pid }
        if ($prev.llama_embed_pid -and (Get-Process -Id $prev.llama_embed_pid -ErrorAction SilentlyContinue)) { $pids.llama_embed_pid = $prev.llama_embed_pid }
        if ($prev.llama_rerank_pid -and (Get-Process -Id $prev.llama_rerank_pid -ErrorAction SilentlyContinue)) { $pids.llama_rerank_pid = $prev.llama_rerank_pid }
        if ($prev.api_pid -and (Get-Process -Id $prev.api_pid -ErrorAction SilentlyContinue)) { $pids.api_pid = $prev.api_pid }
        if ($prev.ui_pid -and (Get-Process -Id $prev.ui_pid -ErrorAction SilentlyContinue)) { $pids.ui_pid = $prev.ui_pid }
        if ($prev.bridge_pid -and (Get-Process -Id $prev.bridge_pid -ErrorAction SilentlyContinue)) { $pids.bridge_pid = $prev.bridge_pid }
    } catch { }
}

# 4.5 默认启用云端对话 API（自动复用系统环境变量 Qwen-API-KEY / DEEPSEEK_API_KEY，不落盘密钥、不默认启动本地 4B 模型）
function Get-EnvAnyScope {
    param([string]$Name)
    foreach ($scope in @("Process", "User", "Machine")) {
        $v = [Environment]::GetEnvironmentVariable($Name, $scope)
        if ($v -and $v.Trim()) { return $v.Trim() }
    }
    return ""
}

if (-not $env:KW_LLM_API_KEY) {
    $qwenKey = Get-EnvAnyScope -Name "Qwen-API-KEY"
    if ($qwenKey) {
        $env:KW_LLM_API_KEY = $qwenKey
        if (-not $env:KW_LLM_BASE_URL)         { $env:KW_LLM_BASE_URL = "https://maas.qianwenaiapi.com/compatible-mode/v1" }
        if (-not $env:KW_LLM_MODEL)            { $env:KW_LLM_MODEL = "deepseek-v4.1-flash" }
        if (-not $env:KW_LLM_DISABLE_THINKING) { $env:KW_LLM_DISABLE_THINKING = "true" }
        Write-Host "[KW] 已从系统环境变量自动加载 Qwen-API-KEY（不落盘明文密钥）。" -ForegroundColor Green
    } else {
        $dsKey = Get-EnvAnyScope -Name "DEEPSEEK_API_KEY"
        if ($dsKey) {
            $env:KW_LLM_API_KEY = $dsKey
            if (-not $env:KW_LLM_BASE_URL) { $env:KW_LLM_BASE_URL = "https://api.deepseek.com/v1" }
            if (-not $env:KW_LLM_MODEL)    { $env:KW_LLM_MODEL = "deepseek-chat" }
            Write-Host "[KW] 已从系统环境变量自动加载 DEEPSEEK_API_KEY（不落盘明文密钥）。" -ForegroundColor Green
        }
    }
}

$hasRemoteLlm = ($env:KW_LLM_BASE_URL -and $env:KW_LLM_MODEL -and $env:KW_LLM_API_KEY)
if ($hasRemoteLlm) {
    if (-not $env:KW_ALLOW_REMOTE) { $env:KW_ALLOW_REMOTE = "true" }
    if (-not $env:KW_MODEL_OFFLINE) { $env:KW_MODEL_OFFLINE = "false" }
    Write-Host "[KW] 对话模型模式: 云端 API (endpoint=$env:KW_LLM_BASE_URL, model=$env:KW_LLM_MODEL, disable_thinking=$env:KW_LLM_DISABLE_THINKING)" -ForegroundColor Green
} elseif (-not $WithLocalChatModel -and -not $env:KW_LOCAL_CHAT_URL) {
    Write-Warning "[KW] 当前默认使用云端 API 且不启动本地 4B 模型，但未检测到 KW_LLM_* 或系统环境变量 Qwen-API-KEY / DEEPSEEK_API_KEY。"
    Write-Warning "[KW] 请设置环境变量，或参考 scripts\local.env.example 配置 .kw\secrets\local.env 后重启。"
}

# 4.6 本地模型服务（默认仅自动拉起轻量级本地向量模型 Qwen3-Embedding-0.6B:18638 与本地精排模型 Qwen3-Reranker-0.6B:18639；优先使用 CUDA GPU 加速并自动回退 CPU）
if (-not $NoLocalModels) {
    $llamaCudaExe = "D:\agent\models\llama-cpp-cuda\llama-server.exe"
    $llamaCpuExe = "D:\agent\models\qwen3.5-4b\.runtime\llama-b11424\llama-server.exe"
    $useGpu = $false
    if (-not $CpuOnly -and (Test-Path $llamaCudaExe) -and (Test-Path (Join-Path (Split-Path $llamaCudaExe -Parent) "ggml-cuda.dll"))) {
        $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($smi) {
            $prevPref = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                & nvidia-smi -L 2>$null | Out-Null
                $useGpu = ($LASTEXITCODE -eq 0)
            } finally {
                $ErrorActionPreference = $prevPref
            }
        }
    }
    $llamaExe = if ($useGpu) { $llamaCudaExe } else { $llamaCpuExe }
    $modelSlots = if ($useGpu) { 4 } else { 1 }
    $modelContext = 4096 * $modelSlots
    $nGpuLayers = if ($useGpu) { "99" } else { "0" }
    if ($useGpu) {
        Write-Host "[KW] 本地模型运行时: CUDA GPU 加速 ($llamaExe, --n-gpu-layers $nGpuLayers)" -ForegroundColor Green
    } else {
        Write-Host "[KW] 本地模型运行时: CPU 模式 ($llamaExe, --n-gpu-layers 0)" -ForegroundColor DarkCyan
    }
    $chatGguf = "D:\agent\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf"
    $embedGguf = "D:\agent\models\qwen3-embedding-0.6b-gguf\Qwen3-Embedding-0.6B-Q8_0.gguf"
    $rerankGguf = "D:\agent\models\qwen3-reranker-0.6b-gguf\Qwen3-Reranker-0.6B-Q8_0.gguf"

    if ($WithLocalChatModel -and -not $env:KW_LOCAL_CHAT_URL) {
        if (Test-TcpPort -Port $LocalChatPort) {
            Write-Host "[KW] 本地对话模型服务已在 127.0.0.1:$LocalChatPort 运行，自动复用。" -ForegroundColor Green
            $env:KW_LOCAL_CHAT_URL = "http://127.0.0.1:$LocalChatPort/v1/chat/completions"
            if (-not $env:KW_LOCAL_CHAT_MODEL) { $env:KW_LOCAL_CHAT_MODEL = "qwen3.5-4b-local" }
        } elseif ((Test-Path $llamaExe) -and (Test-Path $chatGguf)) {
            Write-Host "[KW] 正在后台启动本地对话模型 Qwen3.5-4B (127.0.0.1:$LocalChatPort)..." -ForegroundColor Cyan
            $chatProc = Start-Process -FilePath $llamaExe `
                -ArgumentList @(
                    "--host", "127.0.0.1", "--port", "$LocalChatPort",
                    "--model", $chatGguf, "--alias", "qwen3.5-4b-local",
                    "--ctx-size", "8192", "--threads", "6", "--parallel", "1", "--n-gpu-layers", "$nGpuLayers"
                ) `
                -WorkingDirectory (Split-Path $llamaExe -Parent) `
                -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $RunDir "llama-chat.out.log") `
                -RedirectStandardError (Join-Path $RunDir "llama-chat.err.log") `
                -PassThru
            $pids.llama_chat_pid = $chatProc.Id
            $modelDeadline = (Get-Date).AddSeconds(60)
            $chatUp = $false
            while ((Get-Date) -lt $modelDeadline) {
                if ($chatProc.HasExited) {
                    Write-Warning "[KW] 本地对话模型进程提前退出 (exit=$($chatProc.ExitCode))，请检查 $(Join-Path $RunDir 'llama-chat.err.log')"
                    break
                }
                if (Test-TcpPort -Port $LocalChatPort) { $chatUp = $true; break }
                Start-Sleep -Seconds 2
            }
            if ($chatUp) {
                $env:KW_LOCAL_CHAT_URL = "http://127.0.0.1:$LocalChatPort/v1/chat/completions"
                if (-not $env:KW_LOCAL_CHAT_MODEL) { $env:KW_LOCAL_CHAT_MODEL = "qwen3.5-4b-local" }
                Write-Host "[KW] 本地对话模型已就绪 (PID=$($chatProc.Id), 127.0.0.1:$LocalChatPort)。" -ForegroundColor Green
            } else {
                Write-Warning "[KW] 本地对话模型在 60s 内未就绪，将继续启动 KW 服务（可查看 llama-chat.err.log）。"
            }
        }
    }

    if (-not $env:KW_EMBEDDING_BASE_URL) {
        $embedModel = "kw-acceptance-embedding"
        if ($env:KW_EMBEDDING_MODEL) { $embedModel = $env:KW_EMBEDDING_MODEL }
        $previousEmbedPid = $pids.llama_embed_pid
        if (Test-TcpPort -Port $LocalEmbedPort) {
            if (-not (Test-KwEmbeddingReady -Port $LocalEmbedPort -Model $embedModel)) {
                throw "[KW] 端口 $LocalEmbedPort 上的服务未通过模型名和向量响应检查，拒绝复用。"
            }
            Write-Host "[KW] 已验证并复用本地向量服务 (127.0.0.1:$LocalEmbedPort)。" -ForegroundColor Green
        } elseif ((Test-Path $llamaExe) -and (Test-Path $embedGguf)) {
            Assert-KwEmbeddingPortAvailable -Port $LocalEmbedPort
            if ($embedModel -cne "kw-acceptance-embedding") {
                throw "[KW] 自定义向量模型请同时指定 -EmbeddingUrl 和 -EmbeddingModel。"
            }
            Write-Host "[KW] 正在后台启动本地向量模型 Qwen3-Embedding-0.6B (127.0.0.1:$LocalEmbedPort)..." -ForegroundColor Cyan
            $embedProc = Start-Process -FilePath $llamaExe `
                -ArgumentList @(
                    "--host", "127.0.0.1", "--port", "$LocalEmbedPort",
                    "--model", $embedGguf, "--alias", "kw-acceptance-embedding",
                    "--ctx-size", "$modelContext", "--parallel", "$modelSlots", "--threads", "4", "--n-gpu-layers", "$nGpuLayers",
                    "--embedding", "--pooling", "last", "--embd-normalize", "2", "--no-webui"
                ) `
                -WorkingDirectory (Split-Path $llamaExe -Parent) `
                -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $RunDir "llama-embed.out.log") `
                -RedirectStandardError (Join-Path $RunDir "llama-embed.err.log") `
                -PassThru
            $pids.llama_embed_pid = $embedProc.Id
            $modelDeadline = (Get-Date).AddSeconds(60)
            $embedUp = $false
            while ((Get-Date) -lt $modelDeadline -and -not $embedProc.HasExited) {
                if (Test-KwEmbeddingReady -Port $LocalEmbedPort -Model $embedModel) {
                    $embedUp = $true
                    break
                }
                Start-Sleep -Seconds 2
            }
            if (-not $embedUp -or $embedProc.HasExited) {
                if (-not $embedProc.HasExited) { $embedProc.Kill() }
                throw "[KW] 向量模型在端口 $LocalEmbedPort 启动失败，请查看 llama-embed.err.log。"
            }
            Write-Host "[KW] 本地向量模型已就绪 (PID=$($embedProc.Id), 127.0.0.1:$LocalEmbedPort)。" -ForegroundColor Green
        } else {
            throw "[KW] 缺少本地向量模型或运行文件。请配置 -EmbeddingUrl 或显式使用 -NoLocalModels。"
        }
        # Only retire our previous process once the replacement passed its health check.
        if ($Restart -and $previousEmbedPid) {
            Stop-KwPreviousEmbedding $previousEmbedPid $LocalEmbedPort $llamaExe $embedGguf
            if ($pids.llama_embed_pid -eq $previousEmbedPid -and
                -not (Get-Process -Id $previousEmbedPid -ErrorAction SilentlyContinue)) {
                $pids.llama_embed_pid = $null
            }
        }
        $env:KW_EMBEDDING_BASE_URL = "http://127.0.0.1:$LocalEmbedPort/v1"
        $env:KW_EMBEDDING_MODEL = $embedModel
    }

    if (-not $NoLocalReranker -and -not $env:KW_RERANK_BASE_URL) {
        $rerankModel = "kw-local-reranker"
        if ($env:KW_RERANK_MODEL) { $rerankModel = $env:KW_RERANK_MODEL }
        if (Test-TcpPort -Port $LocalRerankPort) {
            if (Test-KwRerankReady -Port $LocalRerankPort -Model $rerankModel) {
                Write-Host "[KW] 已验证并复用本地精排服务 (127.0.0.1:$LocalRerankPort)。" -ForegroundColor Green
                $env:KW_RERANK_BASE_URL = "http://127.0.0.1:$LocalRerankPort/v1"
                $env:KW_RERANK_MODEL = $rerankModel
            } else {
                Write-Warning "[KW] 端口 $LocalRerankPort 未通过本地精排探针，跳过复用（精排降级为未启用）。"
            }
        } elseif ((Test-Path $llamaExe) -and (Test-Path $rerankGguf)) {
            Write-Host "[KW] 正在后台启动本地精排模型 Qwen3-Reranker-0.6B (127.0.0.1:$LocalRerankPort)..." -ForegroundColor Cyan
            $rerankProc = Start-Process -FilePath $llamaExe `
                -ArgumentList @(
                    "--host", "127.0.0.1", "--port", "$LocalRerankPort",
                    "--model", $rerankGguf, "--alias", $rerankModel,
                    "--ctx-size", "4096", "--parallel", "1", "--threads", "4", "--n-gpu-layers", "$nGpuLayers",
                    "--reranking", "--no-webui"
                ) `
                -WorkingDirectory (Split-Path $llamaExe -Parent) `
                -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $RunDir "llama-rerank.out.log") `
                -RedirectStandardError (Join-Path $RunDir "llama-rerank.err.log") `
                -PassThru
            $pids.llama_rerank_pid = $rerankProc.Id
            $modelDeadline = (Get-Date).AddSeconds(60)
            $rerankUp = $false
            while ((Get-Date) -lt $modelDeadline -and -not $rerankProc.HasExited) {
                if (Test-KwRerankReady -Port $LocalRerankPort -Model $rerankModel) {
                    $rerankUp = $true
                    break
                }
                Start-Sleep -Seconds 2
            }
            if ($rerankUp -and -not $rerankProc.HasExited) {
                $env:KW_RERANK_BASE_URL = "http://127.0.0.1:$LocalRerankPort/v1"
                $env:KW_RERANK_MODEL = $rerankModel
                Write-Host "[KW] 本地精排模型已就绪 (PID=$($rerankProc.Id), 127.0.0.1:$LocalRerankPort)。" -ForegroundColor Green
            } else {
                if (-not $rerankProc.HasExited) { $rerankProc.Kill() }
                $pids.llama_rerank_pid = $null
                Write-Warning "[KW] 本地精排模型在端口 $LocalRerankPort 启动失败，将自动降级为无精排模式（查看 llama-rerank.err.log）。"
            }
        }
    }
}

# 5. 启动 FastAPI (kw serve)
$apiHealthUrl = "http://127.0.0.1:$ApiPort/healthz"
$apiRunning = $false
try {
    $h = Invoke-WebRequest -Uri $apiHealthUrl -UseBasicParsing -TimeoutSec 2
    if ($h.StatusCode -eq 200) { $apiRunning = $true }
} catch { }

if ($apiRunning) {
    Write-Host "[KW] FastAPI 已在 http://127.0.0.1:$ApiPort 运行（如需重启请加 -Restart）。" -ForegroundColor Yellow
} else {
    Write-Host "[KW] 正在后台启动 FastAPI (http://127.0.0.1:$ApiPort)..." -ForegroundColor Cyan
    $apiProc = Start-Process -FilePath $PythonExe `
        -ArgumentList @("-m", "knowledge_weaver.cli", "serve", "--port", "$ApiPort") `
        -WorkingDirectory $KwSourceDir `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $RunDir "api.out.log") `
        -RedirectStandardError (Join-Path $RunDir "api.err.log") `
        -PassThru
    $pids.api_pid = $apiProc.Id

    $apiDeadline = (Get-Date).AddSeconds(45)
    while ((Get-Date) -lt $apiDeadline) {
        if ($apiProc.HasExited) {
            $errTail = Get-Content (Join-Path $RunDir "api.err.log") -Tail 25 -ErrorAction SilentlyContinue
            throw "KW FastAPI 启动失败（进程已退出，exit=$($apiProc.ExitCode)）：`n$($errTail -join "`n")"
        }
        try {
            $h = Invoke-WebRequest -Uri $apiHealthUrl -UseBasicParsing -TimeoutSec 2
            if ($h.StatusCode -eq 200) {
                $apiRunning = $true
                break
            }
        } catch { }
        Start-Sleep -Seconds 1
    }
    if (-not $apiRunning) {
        throw "KW FastAPI 在 45s 内未响应 /healthz，请查看日志: $(Join-Path $RunDir 'api.err.log')"
    }
    Write-Host "[KW] FastAPI 已就绪 (PID=$($apiProc.Id))。" -ForegroundColor Green
}

# 6. 启动 Streamlit UI (kw ui)
if (-not $NoUi) {
    if (Test-TcpPort -Port $UiPort) {
        Write-Host "[KW] Streamlit UI 已在 http://127.0.0.1:$UiPort 运行。" -ForegroundColor Yellow
    } else {
        Write-Host "[KW] 正在后台启动 Streamlit UI (http://127.0.0.1:$UiPort)..." -ForegroundColor Cyan
        $uiProc = Start-Process -FilePath $PythonExe `
            -ArgumentList @("-m", "knowledge_weaver.cli", "ui", "--port", "$UiPort", "--api-url", "http://127.0.0.1:$ApiPort") `
            -WorkingDirectory $KwSourceDir `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $RunDir "ui.out.log") `
            -RedirectStandardError (Join-Path $RunDir "ui.err.log") `
            -PassThru
        $pids.ui_pid = $uiProc.Id

        $uiDeadline = (Get-Date).AddSeconds(30)
        $uiUp = $false
        while ((Get-Date) -lt $uiDeadline) {
            if ($uiProc.HasExited) {
                $errTail = Get-Content (Join-Path $RunDir "ui.err.log") -Tail 20 -ErrorAction SilentlyContinue
                throw "KW Streamlit UI 启动失败：`n$($errTail -join "`n")"
            }
            if (Test-TcpPort -Port $UiPort) {
                $uiUp = $true
                break
            }
            Start-Sleep -Seconds 1
        }
        if (-not $uiUp) {
            Write-Warning "[KW] Streamlit UI 端口 $UiPort 暂未就绪，请检查日志 $(Join-Path $RunDir 'ui.err.log')"
        } else {
            Write-Host "[KW] Streamlit UI 已就绪 (PID=$($uiProc.Id))。" -ForegroundColor Green
        }
    }
}

# 7. 自动连接 KnowSphere RabbitMQ Bridge（通过环境变量传入连接串，不暴露密码到命令行）
$ksEnvFile = Join-Path $KnowSphereDir ".env"
$ksEnv = Read-DotEnvMap -Path $ksEnvFile
$rmqPort = if ($ksEnv["KNOWSPHERE_RABBITMQ_PORT"]) { [int]$ksEnv["KNOWSPHERE_RABBITMQ_PORT"] } else { 5672 }
$rmqOpen = Test-TcpPort -Port $rmqPort

$shouldStartBridge = (-not $NoMqBridge) -and ($WithMqBridge -or $rmqOpen)
if ($shouldStartBridge) {
    if (-not $rmqOpen) {
        throw "指定了 -WithMqBridge，但 RabbitMQ (127.0.0.1:$rmqPort) 未监听。请先运行 KnowSphere 的 start-ks.ps1。"
    }
    $existingBridge = $pids.bridge_pid -and (Get-Process -Id $pids.bridge_pid -ErrorAction SilentlyContinue)
    if ($existingBridge) {
        Write-Host "[KW] MQ Bridge 已在运行 (PID=$($pids.bridge_pid))。" -ForegroundColor Yellow
    } else {
        $rmqUser = if ($ksEnv["KNOWSPHERE_RABBITMQ_USER"]) { $ksEnv["KNOWSPHERE_RABBITMQ_USER"] } else { "knowsphere" }
        $rmqPass = if ($ksEnv["KNOWSPHERE_RABBITMQ_PASSWORD"]) { $ksEnv["KNOWSPHERE_RABBITMQ_PASSWORD"] } else { "knowsphere_local_dev" }
        $encodedRmqUser = [System.Uri]::EscapeDataString($rmqUser)
        $encodedRmqPass = [System.Uri]::EscapeDataString($rmqPass)
        $env:KW_RABBITMQ_URL = "amqp://${encodedRmqUser}:${encodedRmqPass}@127.0.0.1:${rmqPort}/%2F"
        $ksBackendPort = if ($ksEnv["KNOWSPHERE_BACKEND_PORT"]) { $ksEnv["KNOWSPHERE_BACKEND_PORT"] } else { "8080" }
        $env:KW_KS_INTERNAL_API_URL = "http://127.0.0.1:$ksBackendPort"
        if (-not $env:KW_KS_INTERNAL_SYNC_TOKEN) {
            if ($ksEnv["KNOWSPHERE_INTERNAL_SYNC_TOKEN"]) {
                $env:KW_KS_INTERNAL_SYNC_TOKEN = $ksEnv["KNOWSPHERE_INTERNAL_SYNC_TOKEN"]
            } else {
                $ksVarDir = Join-Path $KnowSphereDir "var"
                $ksTokenFile = Join-Path $ksVarDir "internal_sync_token"
                if (Test-Path $ksTokenFile) {
                    $persistedSyncToken = (Get-Content -Path $ksTokenFile -Raw -Encoding UTF8).Trim()
                    if ($persistedSyncToken) {
                        $env:KW_KS_INTERNAL_SYNC_TOKEN = $persistedSyncToken
                    }
                }
            }
        }

        Write-Host "[KW] 检测到 KnowSphere RabbitMQ (127.0.0.1:$rmqPort)，正在后台启动 kw mq-bridge..." -ForegroundColor Cyan
        $bridgeProc = Start-Process -FilePath $PythonExe `
            -ArgumentList @("-m", "knowledge_weaver.cli", "mq-bridge", "--api-url", "http://127.0.0.1:$ApiPort") `
            -WorkingDirectory $KwSourceDir `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $RunDir "mq-bridge.out.log") `
            -RedirectStandardError (Join-Path $RunDir "mq-bridge.err.log") `
            -PassThru
        Start-Sleep -Seconds 2
        if ($bridgeProc.HasExited) {
            $errTail = Get-Content (Join-Path $RunDir "mq-bridge.err.log") -Tail 20 -ErrorAction SilentlyContinue
            throw "kw mq-bridge 启动失败（exit=$($bridgeProc.ExitCode)）：`n$($errTail -join "`n")"
        }
        $pids.bridge_pid = $bridgeProc.Id
        Write-Host "[KW] kw mq-bridge 已连接 RabbitMQ (PID=$($bridgeProc.Id))。" -ForegroundColor Green
    }
} elseif (-not $NoMqBridge) {
    Write-Host "[KW] 未检测到 KnowSphere RabbitMQ (127.0.0.1:$rmqPort)，已跳过 mq-bridge（启动 KS 后可再次执行本脚本自动挂载）。" -ForegroundColor DarkYellow
}

$pids | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

# 8. 输出就绪摘要
$readySummary = ""
try {
    $r = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/readyz" -TimeoutSec 3
    $readySummary = "status=$($r.status), can_answer=$($r.can_answer)"
} catch { }

Write-Host ""
Write-Host "[KW] KnowledgeWeaver 启动完成！" -ForegroundColor Green
Write-Host "  FastAPI 服务:  http://127.0.0.1:$ApiPort  (/healthz, /readyz)"
if ($readySummary) {
    Write-Host "  就绪状态:      $readySummary"
}
if (-not $NoUi) {
    Write-Host "  Streamlit UI:  http://127.0.0.1:$UiPort"
}
Write-Host "  多空间模式:    KW_MULTI_CORPUS=$env:KW_MULTI_CORPUS"
Write-Host "  数据目录:      $env:KW_DATA_DIR"
Write-Host "  允许文档目录:  $env:KW_ALLOWED_ROOTS"
Write-Host "  来源映射文件:  $env:KW_KS_SOURCE_MAP_PATH"
Write-Host "  日志与 PID:    $RunDir"
Write-Host ""
& docker compose --env-file $composeEnvFile -f $ComposeFile ps --format "table {{.Name}}`t{{.Status}}`t{{.Ports}}"
