param(
    [string]$RemoteHost = "teleai",
    [string]$RemoteRootDir = "/root/autoresearch-hyperbolic-runs",
    [string]$RemoteVenvActivate = "/root/autoresearch-hyperbolic-runtime/.venv/bin/activate",
    [int]$NprocPerNode = 1,
    [int]$MaxGpuWaitSeconds = 43200,
    [int]$TimeoutSeconds = 1800,
    [double]$PollSeconds = 30,
    [string]$LogPath = "",
    [switch]$QueueOnRemote
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $LogPath) {
    $LogPath = Join-Path $repoRoot ".remote\baseline-train.log"
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $LogPath) | Out-Null

$env:REMOTE_HOST = $RemoteHost
$env:REMOTE_ROOT_DIR = $RemoteRootDir
$env:REMOTE_VENV_ACTIVATE = $RemoteVenvActivate

Set-Location $repoRoot
$pythonArgs = @(
    "scripts/remote_run.py",
    "--nproc-per-node", $NprocPerNode,
    "--max-gpu-wait-seconds", $MaxGpuWaitSeconds,
    "--timeout-seconds", $TimeoutSeconds,
    "--poll-seconds", $PollSeconds,
    "--keep-remote",
    "--log-path", $LogPath
)

if ($QueueOnRemote) {
    $pythonArgs += "--queue-on-remote"
}

python @pythonArgs

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
