"""Dev tool: renders every filter on a test photo into one contact sheet image.

Usage: python tools/contact_sheet.py <photo> <out.jpg>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

from funnyfaces.colors import COLORS  # noqa: E402
from funnyfaces.render import FilterState, render  # noqa: E402
from funnyfaces.stickers import STICKERS, prepare_all  # noqa: E402
from funnyfaces.tracker import FaceTracker  # noqa: E402
from funnyfaces.warps import WARPS  # noqa: E402


def main():
    app = QGuiApplication(sys.argv)  # noqa: F841 - needed for QPainter fonts
    prepare_all()
    img = cv2.imread(sys.argv[1])
    s = 640 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s)
    faces = FaceTracker(video=False).detect(img)
    print("faces:", len(faces))
    tiles = []
    for w in WARPS[1:]:
        tiles.append((w.name, render(img, faces, FilterState(warp=w.key, strength=1.0), 0.3)))
    for c in COLORS[1:]:
        tiles.append((c.name, render(img, faces, FilterState(color=c.key), 0.3)))
    for st in STICKERS:
        tiles.append((st.name, render(img, faces, FilterState(stickers={st.key}), 0.3)))
    th, tw = img.shape[0] // 2, img.shape[1] // 2
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, (name, t) in enumerate(tiles):
        r, c = divmod(i, cols)
        t = cv2.resize(t, (tw, th))
        cv2.putText(t, name.encode("ascii", "replace").decode(), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
    cv2.imwrite(sys.argv[2], sheet)


if __name__ == "__main__":
    main()
