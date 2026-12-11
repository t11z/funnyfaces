# Funny Faces

Windows-App für lustige Fotos: Live-Webcam mit Gesichtsfiltern, oder vorhandene Fotos laden und verändern.

- **Gesicht verformen**: Glubschaugen, Mini-Augen, Riesennase, Großmaul, Dauergrinsen, Alien, Pausbacken, Eierkopf, Langgesicht, Gequetscht, Strudel, Wackelpudding (Stärke regelbar)
- **Farben**: Grünling, Blaumann, Tomatenkopf, Regenbogen (nur Gesichtshaut), Wärmebild, Comic, Pop-Art, Neon, Opas Foto, Zensiert
- **Accessoires** (folgen dem Gesicht, kombinierbar): Sonnenbrille, Nerd-Brille, Schnurrbart, Clownsnase, Partyhut, Krone, Kätzchen, Teufelchen, Hasenzähne, Verliebt (fliegende Herzen), Regenbogen-Spucke (Mund aufmachen!)
- Selbstauslöser, Spiegeln, Zufallskombination, Drag & Drop von Fotos, mehrere Gesichter gleichzeitig
- Fotos landen in `Bilder\Funny Faces`
- Windows-11-Optik: Mica-Hintergrund, Systemakzentfarbe, Hell/Dunkel nach Systemeinstellung

Tastatur: `Leertaste` Foto, `Strg+O` öffnen, `Strg+S` speichern, `R` Zufall, `Esc` zurücksetzen.

## Starten

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

## Als einzelne .exe bauen

```powershell
.\build.ps1
```

Ergebnis: `dist\FunnyFaces.exe` (eine Datei, ca. 155 MB, keine Installation nötig).

## Technik

Python, [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (478 Gesichtspunkte), OpenCV für Verformung und Farbeffekte, PySide6 (Qt) für die Oberfläche, PyInstaller fürs Paket. Die Accessoires werden beim Start per QPainter als Vektorgrafik gezeichnet, es gibt also keine fremden Bilddateien.

Zum Testen ohne Webcam: `$env:FUNNYFACES_FAKE_CAM = "C:\pfad\zu\foto.jpg"` spielt ein Foto als wackelnde Kamera ab. `tools\contact_sheet.py` rendert alle Filter auf ein Foto, `tools\screenshot.py` macht einen Screenshot des Fensters.

Das Modell `funnyfaces/assets/face_landmarker.task` stammt von Google MediaPipe (Apache 2.0).
