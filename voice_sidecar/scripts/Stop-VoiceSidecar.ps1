[CmdletBinding()]
param(
    [ValidateSet("Ubuntu", "Ubuntu-24.04")]
    [string]$Distro = "Ubuntu",

    [string]$StateRoot = "",

    [switch]$SkipFasterWhisperTunnel
)

$ErrorActionPreference = "Stop"

function Get-InstalledWslDistros {
    $raw = & wsl.exe --list --quiet
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to list WSL distributions."
    }
    return @(
        $raw | ForEach-Object {
            ($_ -replace [char]0, "").Trim()
        } | Where-Object { $_ }
    )
}

function Convert-ToWslPath {
    param([Parameter(Mandatory)][string]$WindowsPath)

    $converted = & wsl.exe -d $Distro --exec wslpath -a $WindowsPath
    if ($LASTEXITCODE -ne 0) {
        throw "Could not translate Windows path for $Distro`: $WindowsPath"
    }
    return ($converted | Select-Object -First 1).Trim()
}

$installed = Get-InstalledWslDistros
if ($installed -notcontains $Distro) {
    throw "$Distro is not installed. There is no voice sidecar to stop there."
}
if ($StateRoot -match "^[A-Za-z]:") {
    throw "StateRoot must be a Linux path on the Ubuntu ext4 filesystem, not a Windows path."
}

$stopScript = (Resolve-Path (Join-Path $PSScriptRoot "stop_wsl.sh")).Path
$wslStopScript = Convert-ToWslPath $stopScript

$arguments = @(
    "-d", $Distro,
    "--exec",
    "bash", $wslStopScript
)
if ($StateRoot) {
    $arguments += @("--state-root", $StateRoot)
}

Write-Host "Stopping only the recorded Maya voice-sidecar processes in $Distro..."
& wsl.exe @arguments
$voiceStopExitCode = $LASTEXITCODE

$tunnelScript = Join-Path $PSScriptRoot "gemma_ssh_tunnel.py"
if (Test-Path -LiteralPath $tunnelScript) {
    $wslTunnelScript = Convert-ToWslPath $tunnelScript
    Write-Host "Stopping the recorded Gemma SSH tunnel, if present..."
    & wsl.exe -d $Distro --exec python3 $wslTunnelScript stop --json
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "The Gemma SSH tunnel did not stop cleanly."
    }
}

if (-not $SkipFasterWhisperTunnel) {
    $fasterWhisperTunnelScript = Join-Path `
        $PSScriptRoot `
        "faster_whisper_ssh_tunnel.py"
    if (Test-Path -LiteralPath $fasterWhisperTunnelScript) {
        $wslFasterWhisperTunnelScript = Convert-ToWslPath `
            $fasterWhisperTunnelScript
        Write-Host "Stopping the recorded Faster Whisper SSH tunnel, if present..."
        & wsl.exe `
            -d $Distro `
            --exec `
            python3 `
            $wslFasterWhisperTunnelScript `
            stop `
            --json
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "The Faster Whisper SSH tunnel did not stop cleanly."
        }
    }
}

if ($voiceStopExitCode -ne 0) {
    throw "Voice-sidecar stop failed with exit code $voiceStopExitCode."
}
