"""Dev tool: renders one group of filters on a test photo into a contact sheet.

Usage: python tools/sheet.py <warps|colors|stickers|masks|magic|backdrops|frames> <out.jpg> <photo> [photo ...] [--size 520] [--cols 6]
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
    args = sys.argv[1:]
    opts = {"--size": 520, "--cols": 6, "--t": 1.3, "--open": 0.0}
    for o in list(opts):
        if o in args:
            i = args.index(o)
            opts[o] = float(args[i + 1])
            del args[i:i + 2]
    group, out, photos = args[0], args[1], args[2:]
    size, cols, t = int(opts["--size"]), int(opts["--cols"]), opts["--t"]
    app = QGuiApplication(sys.argv[:1])  # noqa: F841 - QPainter needs it
    prepare_all()
    tracker = FaceTracker(video=False)
    tiles = []
    for photo in photos:
        img = cv2.imread(photo)
        s = size / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        faces = tracker.detect(img)
        if opts["--open"]:  # pretend the mouth is open (only moves the landmarks)
            from funnyfaces import landmarks as L
            for f in faces:
                d = np.linalg.norm(f[263] - f[33])
                f[[14, 87, 178, 88, 95, 317, 402, 318, 324], 1] += opts["--open"] * d
        if group == "warps":
            states = [(w.name, FilterState(warp=w.key, strength=1.0)) for w in WARPS[1:]]
        elif group == "colors":
            states = [(c.name, FilterState(color=c.key)) for c in COLORS[1:]]
        elif group == "stickers":
            states = [(st.name, FilterState(stickers={st.key})) for st in STICKERS]
        else:
            from funnyfaces import backdrops, frames, magic, masks
            items, field = {"masks": (masks.MASKS, "mask"), "magic": (magic.MAGICS, "magic"),
                            "backdrops": (backdrops.BACKDROPS, "backdrop"), "frames": (frames.FRAMES, "frame")}[group]
            states = [(x.name, FilterState(**{field: x.key})) for x in items[1:]]
        tiles.append(("Original", img))
        for name, st in states:
            tiles.append((name, render(img, faces, st, t)))
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0][1].shape[:2]
    sheet = np.full((rows * th, cols * tw, 3), 30, np.uint8)
    for i, (name, tile) in enumerate(tiles):
        r, c = divmod(i, cols)
        tile = cv2.resize(tile, (tw, th)).copy()
        label = name.encode("ascii", "replace").decode()
        cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
