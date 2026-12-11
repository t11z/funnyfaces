# Third-party notices

Funny Faces itself is licensed under the [MIT License](LICENSE). It bundles or depends on the following
third-party components.

## Bundled in this repository

| Component | File | License | Source |
| --- | --- | --- | --- |
| MediaPipe Face Landmarker model | `funnyfaces/assets/face_landmarker.task` | Apache-2.0 | [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) |
| MediaPipe selfie segmentation model | `funnyfaces/assets/selfie_segmenter.tflite` | Apache-2.0 | [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) |
| MediaPipe canonical face mesh (vertices, texture coordinates and triangles, converted to NumPy) | `funnyfaces/assets/face_mesh.npz` | Apache-2.0 | [canonical_face_model.obj](https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/modules/face_geometry/data) |
| Open NSFW model (converted to ONNX) | `funnyfaces/assets/nsfw/open_nsfw.onnx` | BSD-2-Clause, see `funnyfaces/assets/nsfw/LICENSE.md` | [Yahoo Open NSFW](https://github.com/yahoo/open_nsfw), ONNX conversion taken from [opennsfw-standalone](https://pypi.org/project/opennsfw-standalone/) |

## Dependencies (installed from PyPI, included in the built .exe)

| Component | License |
| --- | --- |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Apache-2.0 |
| [OpenCV](https://github.com/opencv/opencv-python) | Apache-2.0 (the wheels bundle further libraries, see their notices) |
| [PySide6 / Qt for Python](https://doc.qt.io/qtforpython-6/licenses.html) | LGPL-3.0 |
| [NumPy](https://numpy.org) | BSD-3-Clause |
| [Pillow](https://python-pillow.org) (GIF export) | MIT-CMU |
| [PyInstaller](https://pyinstaller.org) (build only) | GPL-2.0 with an exception that allows distributing the built app under any license |

Qt is used under the LGPL through its unmodified shared libraries. If you distribute the built .exe, include these
notices and the license texts of the components above.

The icons and all artwork (accessories, masks, backdrops and frames) are drawn by the project's own code. Emoji and interface glyphs are rendered
with fonts installed on the user's system and are not part of this repository.
