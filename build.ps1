# Builds dist\FunnyFaces.exe (one file, no installer needed).
# Requires Python 3.11+ on PATH.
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
Write-Host "Fertig: dist\FunnyFaces.exe"
