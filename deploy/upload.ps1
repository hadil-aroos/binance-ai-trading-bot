<#
Upload the bot from this Windows PC to your VPS over SSH (uses Windows' built-in ssh, scp and tar).

First upload (code + .env + current state, so open positions move with it):
    powershell -ExecutionPolicy Bypass -File deploy\upload.ps1 -Server root@203.0.113.10

Later code updates (keeps the server's own .env, state.json and decisions.jsonl):
    powershell -ExecutionPolicy Bypass -File deploy\upload.ps1 -Server root@203.0.113.10 -CodeOnly

Options: -Key C:\path\to\private_key   -RemoteDir binance_ai_bot
Stop the bot on this PC before the first upload, so the two copies don't trade at the same time.
#>
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$RemoteDir = "binance_ai_bot",
    [string]$Key = "",
    [switch]$CodeOnly
)
$ErrorActionPreference = "Stop"
$proj = Split-Path $PSScriptRoot -Parent
$archive = Join-Path $env:TEMP "binance_ai_bot_upload.tgz"

$excludes = @(
    "--exclude=.venv", "--exclude=__pycache__", "--exclude=*.pyc", "--exclude=.git",
    "--exclude=state.json.tmp", "--exclude=state-*.json", "--exclude=decisions-*.jsonl"
)
if ($CodeOnly) {
    $excludes += @("--exclude=.env", "--exclude=state.json", "--exclude=decisions.jsonl")
    Write-Host "Code-only upload: the server keeps its own .env, state.json and decisions.jsonl"
} else {
    Write-Host "Full upload: code + .env (your API keys, sent encrypted over SSH) + state.json + decisions.jsonl"
}

if (Test-Path $archive) { Remove-Item $archive -Force -Confirm:$false }
& tar.exe -czf $archive @excludes -C $proj .
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
$sizeKb = [math]::Round((Get-Item $archive).Length / 1KB)
Write-Host "Packed $sizeKb KB"

$sshArgs = @()
if ($Key) { $sshArgs += @("-i", $Key) }

& scp.exe @sshArgs $archive "${Server}:/tmp/binance_ai_bot_upload.tgz"
if ($LASTEXITCODE -ne 0) { throw "scp failed (check the server address, user and SSH key)" }

$remote = "mkdir -p ~/$RemoteDir && tar -xzf /tmp/binance_ai_bot_upload.tgz -C ~/$RemoteDir " +
          "&& rm -f /tmp/binance_ai_bot_upload.tgz && chmod 600 ~/$RemoteDir/.env 2>/dev/null; " +
          "sed -i 's/\r$//' ~/$RemoteDir/deploy/*.sh ~/$RemoteDir/deploy/*.in; echo Uploaded to ~/$RemoteDir"
& ssh.exe @sshArgs $Server $remote
if ($LASTEXITCODE -ne 0) { throw "remote unpack failed" }
Remove-Item $archive -Force -Confirm:$false

Write-Host ""
if ($CodeOnly) {
    Write-Host "Next: ssh $Server  then  cd ~/$RemoteDir && bash deploy/botctl.sh restart"
} else {
    Write-Host "Next: ssh $Server  then  cd ~/$RemoteDir && bash deploy/setup.sh"
}
