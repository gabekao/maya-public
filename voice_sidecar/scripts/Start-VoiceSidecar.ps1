[CmdletBinding()]
param(
    [ValidateSet("Ubuntu", "Ubuntu-24.04")]
    [string]$Distro = "Ubuntu",

    [string]$StateRoot = "",

    [ValidateSet("Disabled", "ManagedLocal", "External")]
    [string]$GemmaRuntime = "External",

    [string]$GemmaUrl = "",

    [switch]$SkipGemmaTunnel,

    [switch]$EnableFasterWhisper,

    [switch]$DisableFasterWhisper,

    [string]$FasterWhisperUrl = "http://127.0.0.1:18195",

    [ValidateRange(0.25, 30.0)]
    [double]$FasterWhisperTimeoutSeconds = 30.0,

    [switch]$SkipFasterWhisperTunnel,

    [switch]$EmbeddedFasterWhisper,

    [switch]$DisableEmbeddedFasterWhisper,

    [switch]$DisableGemmaTranscription,

    [switch]$EnableGemmaTranscription,

    [switch]$EnableTranscriptRefinement
)

$ErrorActionPreference = "Stop"
if ($EnableFasterWhisper -and $DisableFasterWhisper) {
    throw "Choose either -EnableFasterWhisper or -DisableFasterWhisper, not both."
}
if ($EmbeddedFasterWhisper -and $DisableEmbeddedFasterWhisper) {
    throw "Choose either -EmbeddedFasterWhisper or -DisableEmbeddedFasterWhisper, not both."
}
if ($EnableGemmaTranscription -and $DisableGemmaTranscription) {
    throw "Choose either -EnableGemmaTranscription or -DisableGemmaTranscription, not both."
}
$FasterWhisperEnabled = -not $DisableFasterWhisper
$EmbeddedFasterWhisperEnabled = (
    $FasterWhisperEnabled -and -not $DisableEmbeddedFasterWhisper
)
$GemmaTranscriptionEnabled = $EnableGemmaTranscription -and -not $DisableGemmaTranscription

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
    throw "$Distro is not installed. Install that exact WSL distribution before starting."
}
if ($StateRoot -match "^[A-Za-z]:") {
    throw "StateRoot must be a Linux path on the Ubuntu ext4 filesystem, not a Windows path."
}

$startScript = (Resolve-Path (Join-Path $PSScriptRoot "start_wsl.sh")).Path
$wslStartScript = Convert-ToWslPath $startScript

$arguments = @(
    "-d", $Distro,
    "--exec",
    "bash", $wslStartScript
)
if ($StateRoot) {
    $arguments += @("--state-root", $StateRoot)
}
$gemmaRuntimeValue = switch ($GemmaRuntime) {
    "External" { "external" }
    "ManagedLocal" { "managed-local" }
    default { "disabled" }
}
if (-not $GemmaUrl) {
    $GemmaUrl = if ($GemmaRuntime -eq "External") {
        "http://127.0.0.1:18193"
    } else {
        "http://127.0.0.1:8193"
    }
}
$arguments += @(
    "--gemma-runtime", $gemmaRuntimeValue,
    "--gemma-url", $GemmaUrl,
    "--faster-whisper-enabled", $(if ($FasterWhisperEnabled) { "true" } else { "false" }),
    "--faster-whisper-embedded", $(if ($EmbeddedFasterWhisperEnabled) { "true" } else { "false" }),
    "--faster-whisper-url", $FasterWhisperUrl,
    "--faster-whisper-timeout-seconds",
    $FasterWhisperTimeoutSeconds.ToString(
        [Globalization.CultureInfo]::InvariantCulture
    ),
    "--transcript-refinement-enabled",
    $(if ($EnableTranscriptRefinement) { "true" } else { "false" }),
    "--gemma-transcription-enabled",
    $(if ($GemmaTranscriptionEnabled) { "true" } else { "false" })
)

if ($GemmaRuntime -eq "External" -and -not $SkipGemmaTunnel) {
    $defaultTunnelUrl = "http://127.0.0.1:18193"
    $tunnelScript = Join-Path $PSScriptRoot "gemma_ssh_tunnel.py"
    if ($GemmaUrl -ne $defaultTunnelUrl) {
        Write-Warning (
            "Automatic Gemma tunnel management only supports $defaultTunnelUrl; " +
            "the custom endpoint must already be available."
        )
    }
    elseif (-not (Test-Path -LiteralPath $tunnelScript)) {
        Write-Warning "Gemma tunnel helper is missing: $tunnelScript"
    }
    else {
        $wslTunnelScript = Convert-ToWslPath $tunnelScript
        $tunnelArguments = @(
            "-d",
            $Distro,
            "--exec",
            "python3",
            ('"{0}"' -f $wslTunnelScript),
            "start",
            "--json"
        )
        Write-Host (
            "Starting the loopback-only SSH tunnel to external Gemma " +
            "alongside Qwen startup."
        )
        try {
            Start-Process `
                -FilePath "wsl.exe" `
                -ArgumentList $tunnelArguments `
                -WindowStyle Hidden | Out-Null
        }
        catch {
            Write-Warning (
                "External Gemma tunnel helper could not be launched. " +
                "Continuing with Qwen/DeepSeek voice in degraded mode."
            )
        }
    }
}

if (
    $FasterWhisperEnabled -and
    -not $EmbeddedFasterWhisperEnabled -and
    -not $SkipFasterWhisperTunnel
) {
    $defaultFasterWhisperUrl = "http://127.0.0.1:18195"
    $fasterWhisperTunnelScript = Join-Path $PSScriptRoot "faster_whisper_ssh_tunnel.py"
    if ($FasterWhisperUrl -ne $defaultFasterWhisperUrl) {
        Write-Warning (
            "Automatic Faster Whisper tunnel management only supports " +
            "$defaultFasterWhisperUrl; the custom endpoint must already be available."
        )
    }
    elseif (-not (Test-Path -LiteralPath $fasterWhisperTunnelScript)) {
        Write-Warning (
            "Faster Whisper tunnel helper is missing: $fasterWhisperTunnelScript"
        )
    }
    else {
        $wslFasterWhisperTunnelScript = Convert-ToWslPath $fasterWhisperTunnelScript
        Write-Host (
            "Starting the loopback-only SSH tunnel to the remote GPU " +
            "Faster Whisper service in the background."
        )
        $fasterWhisperTunnelArguments = @(
            "-d",
            $Distro,
            "--exec",
            "python3",
            ('"{0}"' -f $wslFasterWhisperTunnelScript),
            "start",
            "--json"
        )
        try {
            Start-Process `
                -FilePath "wsl.exe" `
                -ArgumentList $fasterWhisperTunnelArguments `
                -WindowStyle Hidden | Out-Null
        }
        catch {
            Write-Warning (
                "The Faster Whisper tunnel helper could not be launched. " +
                "Continuing without the optional Faster Whisper override."
            )
        }
    }
}

Write-Host "Starting Maya voice sidecar in $Distro."
if ($GemmaRuntime -eq "Disabled") {
    Write-Host "Gateway: http://127.0.0.1:8191  Qwen: http://127.0.0.1:8192  Gemma: disabled"
}
else {
    Write-Host "Gateway: http://127.0.0.1:8191  Qwen: http://127.0.0.1:8192  Gemma ($GemmaRuntime): $GemmaUrl"
}
if ($FasterWhisperEnabled) {
    if ($EmbeddedFasterWhisperEnabled) {
        Write-Host "Endpoint ASR: embedded CUDA Faster Whisper (canonical transcript)."
    }
    else {
        Write-Host (
            "Endpoint ASR: remote GPU Faster Whisper at $FasterWhisperUrl " +
            "(timeout $FasterWhisperTimeoutSeconds seconds)."
        )
    }
}
else {
    Write-Host "Endpoint ASR: Faster Whisper disabled."
}
Write-Host "Press Ctrl+C to stop these sidecar processes."
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Voice sidecar exited with code $LASTEXITCODE."
}
