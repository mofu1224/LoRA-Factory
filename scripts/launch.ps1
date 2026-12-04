<#
.SYNOPSIS
Prepares the source checkout and starts LoRA Factory. Called by LoRA-Factory.cmd.

.DESCRIPTION
Setup downloads the pinned uv into tools\uv (size and SHA-256 verified), lets uv
install Python 3.12 into python\ and the locked dependencies into .venv, and keeps
every cache inside the checkout. Nothing is installed into the user profile.
Gui runs Setup and then starts the GUI without a console window.

Written for Windows PowerShell 5.1, which every Windows 11 installation has.
#>
[CmdletBinding()]
param(
    [ValidateSet('Setup', 'Gui')]
    [string]$Mode = 'Gui',
    [switch]$Quiet
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ProgressPreference = 'SilentlyContinue'

# Keep in sync with UV_PIN in src/lora_factory/runtime/toolchain.py (checked by tests).
$UvVersion = '0.13.1'
$UvUrl = 'https://github.com/astral-sh/uv/releases/download/0.13.1/uv-x86_64-pc-windows-msvc.zip'
$UvSha256 = '3b2661a463a5baea7f5076ea2b25ab71d77f36a6c0d809e5350651792f80a672'
$UvSize = 15308685
$PythonVersion = '3.12'

$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$uvDirectory = Join-Path $root 'tools\uv'
$uvExecutable = Join-Path $uvDirectory 'uv.exe'
$uvRecord = Join-Path $uvDirectory 'toolchain.json'
$environmentRoot = Join-Path $root '.venv'
$pythonWindowed = Join-Path $environmentRoot 'Scripts\pythonw.exe'

function Write-Step([string]$Message) {
    if (-not $Quiet) {
        Write-Host $Message
    }
}

function Test-PinnedUv {
    if (-not (Test-Path -LiteralPath $uvExecutable -PathType Leaf)) { return $false }
    if (-not (Test-Path -LiteralPath $uvRecord -PathType Leaf)) { return $false }
    try {
        $record = Get-Content -LiteralPath $uvRecord -Raw -Encoding UTF8 | ConvertFrom-Json
        return ($record.version -eq $UvVersion) -and ($record.sha256 -eq $UvSha256)
    }
    catch {
        return $false
    }
}

# .NET is used for hashing and extraction because the Get-FileHash and Expand-Archive
# script modules are missing when PSModulePath was inherited from PowerShell 7.
function Get-Sha256([string]$Path) {
    $algorithm = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try {
        $bytes = $algorithm.ComputeHash($stream)
    }
    finally {
        $stream.Dispose()
        $algorithm.Dispose()
    }
    return -join ($bytes | ForEach-Object { $_.ToString('x2') })
}

function Install-PinnedUv {
    Write-Step "Downloading uv $UvVersion (first run only) ..."
    if (Test-Path -LiteralPath $uvDirectory) {
        Remove-Item -LiteralPath $uvDirectory -Recurse -Force
    }
    New-Item -ItemType Directory -Path $uvDirectory -Force | Out-Null
    $partial = Join-Path $uvDirectory ".uv-$UvVersion.partial"
    $archive = Join-Path $uvDirectory ".uv-$UvVersion.zip"
    $staging = Join-Path $uvDirectory '.extracting'
    try {
        [Net.ServicePointManager]::SecurityProtocol = `
            [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $UvUrl -OutFile $partial -UseBasicParsing -UserAgent 'LoRAFactory-launcher'
        $size = (Get-Item -LiteralPath $partial).Length
        if ($size -ne $UvSize) {
            throw "The uv download has an unexpected size: $size bytes (expected $UvSize)."
        }
        $digest = Get-Sha256 $partial
        if ($digest -ne $UvSha256) {
            throw "The uv download failed SHA-256 verification: $digest"
        }
        Move-Item -LiteralPath $partial -Destination $archive
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($archive, $staging)
        if (-not (Test-Path -LiteralPath (Join-Path $staging 'uv.exe') -PathType Leaf)) {
            throw 'The uv archive did not contain uv.exe.'
        }
        Get-ChildItem -LiteralPath $staging -Force | Move-Item -Destination $uvDirectory
        $json = "{`n  `"name`": `"uv`",`n  `"version`": `"$UvVersion`",`n  `"sha256`": `"$UvSha256`"`n}`n"
        [IO.File]::WriteAllText($uvRecord, $json, (New-Object Text.UTF8Encoding $false))
    }
    finally {
        foreach ($leftover in @($partial, $archive, $staging)) {
            if (Test-Path -LiteralPath $leftover) {
                Remove-Item -LiteralPath $leftover -Recurse -Force
            }
        }
    }
    if (-not (Test-PinnedUv)) {
        throw 'uv could not be prepared in tools\uv.'
    }
}

function Set-DefaultEnvironment([string]$Name, [string]$Value) {
    if ([string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable($Name))) {
        Set-Item -LiteralPath "Env:$Name" -Value $Value
    }
}

function Sync-Environment {
    # The same locations the application uses (util/portable_environment.py).
    Set-DefaultEnvironment 'UV_CACHE_DIR' (Join-Path $root 'cache\uv')
    Set-DefaultEnvironment 'UV_PYTHON_INSTALL_DIR' (Join-Path $root 'python')
    $env:UV_PYTHON_PREFERENCE = 'only-managed'
    $env:UV_PROJECT_ENVIRONMENT = $environmentRoot
    Remove-Item -LiteralPath 'Env:VIRTUAL_ENV' -ErrorAction SilentlyContinue

    Write-Step 'Checking Python 3.12 and the locked dependencies ...'
    $arguments = @('sync', '--frozen', '--no-dev', '--inexact', '--python', $PythonVersion)
    if ($Quiet) {
        $arguments += '--quiet'
    }
    # Start-Process keeps uv's progress on the console and avoids Windows PowerShell
    # turning native stderr output into terminating errors.
    $process = Start-Process -FilePath $uvExecutable -ArgumentList $arguments `
        -WorkingDirectory $root -NoNewWindow -Wait -PassThru
    if ($process.ExitCode -ne 0) {
        throw "uv sync failed with exit code $($process.ExitCode). Check the internet connection and free disk space, then try again."
    }
    if (-not (Test-Path -LiteralPath $pythonWindowed -PathType Leaf)) {
        throw "The Python environment was not created: $environmentRoot"
    }
}

function Start-Gui {
    Write-Step 'Starting LoRA Factory ...'
    $gui = Start-Process -FilePath $pythonWindowed -ArgumentList @('-m', 'lora_factory') `
        -WorkingDirectory $root -PassThru
    # A missing DLL or import error ends the windowed process immediately and silently.
    if ($gui.WaitForExit(5000) -and $gui.ExitCode -ne 0) {
        throw "LoRA Factory exited right after starting (exit code $($gui.ExitCode)). Run 'LoRA-Factory.cmd --console' to see the error."
    }
}

try {
    if (-not (Test-PinnedUv)) {
        Install-PinnedUv
    }
    Sync-Environment
    if ($Mode -eq 'Gui') {
        Start-Gui
    }
    exit 0
}
catch {
    [Console]::Error.WriteLine("ERROR: $($_.Exception.Message)")
    exit 1
}
