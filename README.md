<div align="center">

<img src="funnyfaces/assets/icon.png" width="96" alt="Funny Faces icon">

# Funny Faces 🤪

**Bug eyes, a tiger face and a ghost for your webcam.**<br>
A Windows app for funny photos: put face filters on your live camera picture, or load a photo and edit it.

[![CI](https://github.com/t11z/funnyfaces/actions/workflows/ci.yml/badge.svg)](https://github.com/t11z/funnyfaces/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform: Windows 10 and 11](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D4)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)

<img src="docs/screenshot-accessories.png" width="820" alt="Funny Faces with a party hat and a moustache on a portrait">

</div>

🔒 Everything runs on your own computer. Nothing is uploaded, there is no account and no telemetry.

## ✨ Features

| | |
| --- | --- |
| 👀 **Warp the face** | Bug eyes, baby face, tiny face, big nose, big mouth, big grin, chubby cheeks, big chin, alien, egghead, long face, wide face. The strength is adjustable. |
| 🎨 **Colors** | Glow (beauty look), cinema, film noir, vintage, comic, pop art, neon, thermal and censored. Ogre, blueberry and tomato dye only the skin. |
| 👑 **Accessories** | Sunglasses, nerd glasses, moustache, clown nose, crown, party hat, little devil, in love (rising hearts) and rainbow puke. Three react to your face: fire breath (open your mouth), laser eyes (raise your eyebrows) and steaming mad (frown). They follow the head in 3D and can be combined. |
| 🐯 **Masks** | Puppy, tiger, panda, bunny, kitty and frog with ears that twitch, plus sugar skull, zombie and clown makeup. The paint sits on the face like real face paint: it follows every expression and keeps the light of the room. |
| 👻 **Magic** | Ghost, invisible head, cloak of invisibility, face swap, clones and time scan. For the see-through effects, record the empty background once: step out of the picture for three seconds. |
| 🚀 **Backdrops** | Outer space, under water and jungle replace the room behind you, without a green screen. |
| 🖼️ **Frames** | Museum, instant photo, wanted poster, cover star, breaking news and stamp. |
| 🎬 **Clips** | Record three seconds of the animated picture as MP4 or GIF. |
| 📸 **Camera and photos** | Live webcam with self-timer and mirror, or open a photo and save it in full resolution. Drag and drop works too. |
| 👨‍👩‍👧 **Several faces** | Everyone in the picture gets the filter. |
| 🎲 **Random** | One key for a random combination. |
| 🪟 **Windows 11 look** | Mica backdrop, system accent color, light or dark following the system. |
| 🌍 **Languages** | English and German, following the Windows display language. [Add yours!](CONTRIBUTING.md#add-a-language) |

Photos and clips are saved to `Pictures\Funny Faces`.

## 🖼️ Screenshots

| Warp the face | Colors |
| --- | --- |
| ![Bug eyes warp in the camera view](docs/screenshot-warp.png) | ![Comic look in the camera view](docs/screenshot-colors.png) |

The portraits in the screenshots are AI-generated, they do not show real people.

## ⌨️ Keyboard

| Key | Action |
| --- | --- |
| `Space` | Take photo |
| `Ctrl+O` | Open a photo |
| `Ctrl+S` | Save |
| `R` | Random combination |
| `Esc` | Remove all filters |

## 🛡️ Content filter

- Before a picture is saved, the app checks it locally with [Yahoo Open NSFW](https://github.com/yahoo/open_nsfw).
  If it is classified as explicit (score of 0.8 or more), nothing is saved. Both the filtered picture and the
  original are checked.
- While the preview shows such a picture, the window is excluded from screenshots and screen recordings
  (`SetWindowDisplayAffinity`, Windows 10 version 2004 or later) and appears black there.
- The model runs through OpenCV, nothing is sent to the internet. It mainly recognizes clearly pornographic
  pictures and is not a complete protection. It cannot stop anyone from photographing the screen.

## ⬇️ Download

Get `FunnyFaces-Setup.exe` from the [latest release](https://github.com/t11z/funnyfaces/releases/latest) and run
it. It installs for the current user without administrator rights and adds shortcuts to the Start menu and, if
wanted, the desktop; uninstall it under *Settings > Apps*. Windows SmartScreen may warn because the setup is not
signed; choose *More info*, then *Run anyway*. Each release also lists a SHA-256 checksum.

For all users of a computer, or without questions:
`FunnyFaces-Setup.exe /ALLUSERS /VERYSILENT /SUPPRESSMSGBOXES /NORESTART`.

While Funny Faces runs, its icon is in the notification area; a click brings the window to the front.

## 🚀 Run from source

Requires Windows 10 or 11 and Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

To force a language, set `FUNNYFACES_LANG`, for example `$env:FUNNYFACES_LANG = "de"`.

## 📦 Build the app and the installer

```powershell
.\build.ps1               # app folder and installer
.\build.ps1 -NoInstaller  # app folder only
```

Results: `dist\FunnyFaces\FunnyFaces.exe` (the app folder, runs as it is) and `dist\FunnyFaces-Setup.exe`. The
installer is built with [Inno Setup 6](https://jrsoftware.org/isinfo.php) from `installer\FunnyFaces.iss`; the
script installs Inno Setup with winget or Chocolatey if it is missing. The app is a folder and not a single exe on
purpose: a one-file exe unpacks about 180 MB on every start and took half a minute to open.

## 🔧 How it works

Python, [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
(478 face landmarks and expression scores), the MediaPipe selfie segmenter, OpenCV, PySide6 (Qt) for the user interface, PyInstaller and Inno Setup for packaging.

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
- **Masks** (`funnyfaces/masks.py`, `funnyfaces/mesh.py`): a texture is painted once in the flat layout of
  MediaPipe's canonical face mesh and then mapped onto the tracked face triangle by triangle. The shading of the
  real skin is transferred onto the paint, so it does not look pasted on. Ears and noses are accessories in the 3D
  frame of the head.
- **Magic, backdrops and frames** (`funnyfaces/magic.py`, `funnyfaces/backdrops.py`, `funnyfaces/frames.py`): a
  `Context` (`funnyfaces/context.py`) holds what these effects share for one picture source: the person mask from
  the selfie segmenter (snapped to edges with a guided filter and smoothed over time), the recorded empty
  background with its exposure matched to the current frame, the smoothed expressions and the last frames.
  Without a recorded background, the see-through effects fall back to an estimate painted from the surroundings.
- **Steady picture** (`funnyfaces/landmarks.py`): a One Euro filter smooths the landmarks, strongly while the head
  is still and hardly at all during fast movement.
- **Translations** (`funnyfaces/i18n.py`): English is the source language, other languages are JSON files in
  `funnyfaces/assets/lang`.

### 🧪 Developer tools

- `$env:FUNNYFACES_FAKE_CAM = "C:\path\to\photo.jpg"` plays a photo as a slightly moving camera, for testing
  without a webcam.
- `tools\smoke_test.py` runs every filter on your test photos, checks the translations and the content filter,
  and measures render times.
- `tools\sheet.py` and `tools\closeup.py` render overviews of all effects, `tools\preview.py` renders one
  combination (also as a simulated live sequence, with a background plate), `tools\screenshot.py` takes a
  screenshot of the window.

## 🤝 Contributing

Contributions are very welcome, and you do not need to be an expert:

- 🌍 **Translate** the app into your language, it is a single JSON file
- 🎩 **Draw a new accessory, mask or frame** or invent a new warp or color look
- 🐛 **Report a bug** or fix one
- 📖 **Improve the docs**

Read
[CONTRIBUTING.md](CONTRIBUTING.md) to get started, and please follow the [Code of Conduct](CODE_OF_CONDUCT.md).
Good first contributions are a translation or a new accessory.

## 📄 License

Funny Faces is released under the [MIT License](LICENSE). Bundled models and the libraries it uses have their own
licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
