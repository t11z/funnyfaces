# Funny Faces

[![CI](https://github.com/t11z/funnyfaces/actions/workflows/ci.yml/badge.svg)](https://github.com/t11z/funnyfaces/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A Windows app for funny photos: put face filters on your live webcam picture, or load a photo and edit it.
Everything runs on your own computer, nothing is uploaded.

## Features

- **Warp the face** (adjustable strength): bug eyes, baby face, tiny face, big nose, big mouth, big grin,
  chubby cheeks, big chin, alien, egghead, long face, wide face
- **Colors**: glow (beauty look), cinema, film noir, vintage, comic, pop art, neon, thermal, plus ogre, blueberry
  and tomato (these dye only the skin), censored
- **Accessories** (follow the head in 3D, can be combined): sunglasses, nerd glasses, moustache, clown nose, crown,
  party hat, kitty, little devil, in love (rising hearts), rainbow puke (open your mouth!)
- Self-timer, mirror, random combination, drag and drop of photos, several faces at once
- Photos are saved to `Pictures\Funny Faces`
- Windows 11 look: Mica backdrop, system accent color, light or dark following the system
- English and German user interface, following the Windows display language
  ([add your language](CONTRIBUTING.md#add-a-language))

Keyboard: `Space` take photo, `Ctrl+O` open, `Ctrl+S` save, `R` random, `Esc` reset.

## Content filter

- Before a picture is saved, the app checks it locally with [Yahoo Open NSFW](https://github.com/yahoo/open_nsfw).
  If it is classified as explicit (score of 0.8 or more), nothing is saved. Both the filtered picture and the
  original are checked.
- While the preview shows such a picture, the window is excluded from screenshots and screen recordings
  (`SetWindowDisplayAffinity`, Windows 10 version 2004 or later) and appears black there.
- The model runs through OpenCV, nothing is sent to the internet. It mainly recognizes clearly pornographic
  pictures and is not a complete protection. It cannot stop anyone from photographing the screen.

## Run from source

Requires Windows 10 or 11 and Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

To force a language, set `FUNNYFACES_LANG`, for example `$env:FUNNYFACES_LANG = "de"`.

## Build a single .exe

```powershell
.\build.ps1
```

Result: `dist\FunnyFaces.exe` (one file, about 185 MB, no installation needed).

## How it works

Python, [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
(478 face landmarks), OpenCV, PySide6 (Qt) for the user interface, PyInstaller for packaging.

- **Warps** (`funnyfaces/warps.py`): chains of smooth, fold-free operations anchored to face landmarks. The
  displacement field is computed on a coarse grid, upscaled and sampled bicubically. The same field is inverted for
  the landmarks, so colors and accessories follow the warped face.
- **Skin colors** (`funnyfaces/colors.py`): the skin mask reaches up to the hairline and covers ears and neck. A
  color model learned from the middle of the face separates hair, brows and background, and a guided filter snaps
  the mask to the edges in the picture. Dyeing happens in Lab, so light, shadows and skin texture are kept.
- **Accessories** (`funnyfaces/stickers.py`): the artwork is drawn with QPainter at startup (no third-party image
  files) and kept as a mip pyramid. It is placed in the 3D coordinate frame of the head, so it follows turning,
  nodding and tilting. Temple arms of glasses show on the near side, there are soft shadows on the face, and the
  brightness adapts to the scene.
- **Steady picture** (`funnyfaces/landmarks.py`): a One Euro filter smooths the landmarks, strongly while the head
  is still and hardly at all during fast movement.
- **Translations** (`funnyfaces/i18n.py`): English is the source language, other languages are JSON files in
  `funnyfaces/assets/lang`.

### Developer tools

- `$env:FUNNYFACES_FAKE_CAM = "C:\path\to\photo.jpg"` plays a photo as a slightly moving camera, for testing
  without a webcam.
- `tools\smoke_test.py` runs every filter on your test photos, checks the translations and the content filter,
  and measures render times.
- `tools\sheet.py` and `tools\closeup.py` render overviews of all effects, `tools\screenshot.py` takes a
  screenshot of the window.

## Contributing

Contributions are very welcome: new filters, new languages, bug fixes, better docs. Read
[CONTRIBUTING.md](CONTRIBUTING.md) to get started, and please follow the [Code of Conduct](CODE_OF_CONDUCT.md).
Good first contributions are a translation or a new accessory.

## License

Funny Faces is released under the [MIT License](LICENSE). Bundled models and the libraries it uses have their own
licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
