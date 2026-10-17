[CmdletBinding()]
param(
    [ValidateSet("Ubuntu", "Ubuntu-24.04")]
    [string]$Distro = "Ubuntu",

    [string]$StateRoot = "",

    [switch]$SkipInputModels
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

    # --exec preserves Windows backslashes as one argv value. The generic `--`
    # form is reparsed by WSL and turns D:\path into D:path.
    $converted = & wsl.exe -d $Distro --exec wslpath -a $WindowsPath
    if ($LASTEXITCODE -ne 0) {
        throw "Could not translate Windows path for $Distro`: $WindowsPath"
    }
    return ($converted | Select-Object -First 1).Trim()
}

$installed = Get-InstalledWslDistros
if ($installed -notcontains $Distro) {
    throw "$Distro is not installed. Install that exact WSL distribution before provisioning."
}
if ($StateRoot -match "^[A-Za-z]:") {
    throw "StateRoot must be a Linux path on the Ubuntu ext4 filesystem, not a Windows path."
}

$sidecarDirectory = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$provisionScript = (Resolve-Path (Join-Path $PSScriptRoot "provision_wsl.sh")).Path
$wslSidecarDirectory = Convert-ToWslPath $sidecarDirectory
$wslProvisionScript = Convert-ToWslPath $provisionScript

$arguments = @(
    "-d", $Distro,
    "--exec",
    "bash", $wslProvisionScript,
    "--sidecar-dir", $wslSidecarDirectory
)
if ($StateRoot) {
    $arguments += @("--state-root", $StateRoot)
}
if ($SkipInputModels) {
    $arguments += "--skip-input-models"
}

Write-Host "Provisioning Maya voice sidecar in $Distro..."
Write-Host "Installing Ubuntu prerequisites as the WSL root user..."
$prerequisiteArguments = @(
    "-d", $Distro,
    "-u", "root",
    "--exec",
    "bash", $wslProvisionScript,
    "--sidecar-dir", $wslSidecarDirectory,
    "--install-prerequisites-only"
)
& wsl.exe @prerequisiteArguments
if ($LASTEXITCODE -ne 0) {
    throw "Voice-sidecar prerequisite installation failed with exit code $LASTEXITCODE."
}

$arguments += "--skip-prerequisites"
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Voice-sidecar provisioning failed with exit code $LASTEXITCODE."
}
Write-Host "Provisioning complete."
