# Funny Faces

Windows-App für lustige Fotos: Live-Webcam mit Gesichtsfiltern, oder vorhandene Fotos laden und verändern.

- **Gesicht verformen**: Glubschaugen, Babyface, Mini-Gesicht, Riesennase, Großmaul, Dauergrinsen, Pausbacken, Riesenkinn, Alien, Eierkopf, Langgesicht, Breitgesicht (Stärke regelbar)
- **Farben**: Glow (Beauty-Look), Kino, Film Noir, Opas Foto, Comic, Pop-Art, Neon, Wärmebild, dazu Grünling, Blaumann und Tomatenkopf (färben nur die Haut), Zensiert
- **Accessoires** (folgen dem Kopf in 3D, kombinierbar): Sonnenbrille, Nerd-Brille, Schnurrbart, Clownsnase, Krone, Partyhut, Kätzchen, Teufelchen, Verliebt (aufsteigende Herzen), Regenbogen-Spucke (Mund aufmachen!)
- Selbstauslöser, Spiegeln, Zufallskombination, Drag & Drop von Fotos, mehrere Gesichter gleichzeitig
- Fotos landen in `Bilder\Funny Faces`
- Windows-11-Optik: Mica-Hintergrund, Systemakzentfarbe, Hell/Dunkel nach Systemeinstellung

Tastatur: `Leertaste` Foto, `Strg+O` öffnen, `Strg+S` speichern, `R` Zufall, `Esc` zurücksetzen.

## Jugendschutz

- Vor jedem Speichern prüft die App das Bild lokal mit [Yahoo Open NSFW](https://github.com/yahoo/open_nsfw)
  (BSD-2-Clause, Lizenz liegt unter `funnyfaces/assets/nsfw/`). Wird es als nicht jugendfrei eingestuft
  (Wert ab 0,8), wird nichts gespeichert. Geprüft werden das gefilterte Bild und das Original.
- Solange die Vorschau ein solches Bild zeigt, ist das Fenster für Screenshots und Bildschirmaufnahmen
  gesperrt (`SetWindowDisplayAffinity`, ab Windows 10 Version 2004), es erscheint dort schwarz.
- Das Modell läuft über OpenCV, es wird nichts ins Internet geschickt. Es erkennt vor allem eindeutig
  pornografische Bilder und ist kein vollständiger Schutz: Abfotografieren des Bildschirms verhindert es nicht.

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

Python, [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (478 Gesichtspunkte), OpenCV, PySide6 (Qt) für die Oberfläche, PyInstaller fürs Paket.

- **Verformungen** (`warps.py`): Ketten aus glatten, faltenfreien Einzeloperationen, an Gesichtspunkten verankert. Das Verschiebungsfeld wird grob berechnet, hochskaliert und bikubisch abgetastet. Dasselbe Feld wird für die Gesichtspunkte invertiert, damit Farben und Accessoires dem verformten Gesicht folgen.
- **Hautfarben** (`colors.py`): Die Hautmaske reicht bis zum Haaransatz und über Ohren und Hals. Haare, Brauen und Hintergrund trennt ein Farbmodell ab, das aus der Gesichtsmitte gelernt wird, ein Guided Filter legt die Maske an die Bildkanten. Gefärbt wird in Lab, Licht, Schatten und Hautstruktur bleiben erhalten.
- **Accessoires** (`stickers.py`): Die Grafiken werden beim Start mit QPainter gezeichnet (keine fremden Bilddateien) und als Mip-Pyramide gehalten. Platziert wird im 3D-Koordinatensystem des Kopfes, also mit Drehen, Nicken und Neigen. Brillenbügel erscheinen auf der zugewandten Seite, es gibt weiche Schatten auf dem Gesicht, und die Helligkeit passt sich der Szene an.
- **Ruhiges Bild**: Ein One-Euro-Filter glättet die Gesichtspunkte, stark bei ruhigem Kopf, kaum bei schneller Bewegung.

Zum Testen ohne Webcam: `$env:FUNNYFACES_FAKE_CAM = "C:\pfad\zu\foto.jpg"` spielt ein Foto als wackelnde Kamera ab. `tools\smoke_test.py` lässt alle Filter über die Testfotos laufen und misst die Renderzeit, `tools\sheet.py` und `tools\closeup.py` rendern Übersichten, `tools\screenshot.py` macht einen Screenshot des Fensters.

Das Modell `funnyfaces/assets/face_landmarker.task` stammt von Google MediaPipe (Apache 2.0).
