# PyInstaller build spec: Windows app folder (dist\FunnyFaces\) without console.
# A folder instead of a single file: a one-file exe unpacks about 180 MB to %TEMP% on every start, which
# together with the virus scan took 30 seconds and more. installer\FunnyFaces.iss packs the folder into a setup.
# Build with:  .\build.ps1
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datas = [("funnyfaces/assets", "funnyfaces/assets")]
datas += collect_data_files("mediapipe", includes=["**/*.so", "**/*.dll", "**/*.pyd", "**/*.binarypb", "**/*.txt"])
binaries = collect_dynamic_libs("mediapipe")

excludes = [
    "tkinter", "sounddevice", "IPython", "pytest",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtQuick", "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.QtPdf", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtMultimedia", "PySide6.QtNetwork", "PySide6.QtSql",
    "PySide6.QtOpenGL", "PySide6.QtSvg", "PySide6.QtDesigner", "PySide6.QtBluetooth",
]

a = Analysis(
    ["run.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FunnyFaces",
    icon="funnyfaces/assets/icon.ico",
    console=False,
    upx=False,
    version=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    name="FunnyFaces",
    upx=False,
)
