# Builds the app folder dist\FunnyFaces\ and the installer dist\FunnyFaces-Setup.exe.
# Requires Python 3.11+ on PATH. The installer needs Inno Setup 6; if it is missing, the script installs it with
# winget or Chocolatey. Use -NoInstaller to build only the app folder.
param([switch]$NoInstaller)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install --upgrade pip -q
.\.venv\Scripts\python -m pip install -r requirements.txt pyinstaller -q

if (-not (Test-Path funnyfaces\assets\face_landmarker.task)) {
    Invoke-WebRequest "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" `
        -OutFile funnyfaces\assets\face_landmarker.task
}

.\.venv\Scripts\pyinstaller --noconfirm --clean FunnyFaces.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "Done: dist\FunnyFaces\FunnyFaces.exe"
if ($NoInstaller) { return }

function Find-Iscc {
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($dir in @("${env:ProgramFiles(x86)}\Inno Setup 6", "$env:ProgramFiles\Inno Setup 6",
                       "$env:LOCALAPPDATA\Programs\Inno Setup 6")) {
        if (Test-Path "$dir\ISCC.exe") { return "$dir\ISCC.exe" }
    }
    return $null
}

$iscc = Find-Iscc
if (-not $iscc) {
    Write-Host "Inno Setup 6 not found, installing it ..."
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id JRSoftware.InnoSetup -e --silent --accept-package-agreements --accept-source-agreements
    }
    if (-not (Find-Iscc) -and (Get-Command choco -ErrorAction SilentlyContinue)) {
        choco install innosetup -y --no-progress
    }
    $iscc = Find-Iscc
    if (-not $iscc) { throw "Inno Setup 6 is required for the installer: https://jrsoftware.org/isdl.php (or run with -NoInstaller)" }
}

$version = (Select-String -Path funnyfaces\__init__.py -Pattern '__version__\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
& $iscc /Q "/DAppVersion=$version" installer\FunnyFaces.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Write-Host "Done: dist\FunnyFaces-Setup.exe (version $version)"
