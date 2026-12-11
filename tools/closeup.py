"""Dev tool: close-ups of the face with given accessories. Usage: closeup.py out.jpg photo key[,key] ..."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402
from funnyfaces.render import FilterState, render  # noqa: E402
from funnyfaces.stickers import prepare_all  # noqa: E402
from funnyfaces.tracker import FaceTracker  # noqa: E402

app = QGuiApplication(sys.argv[:1])
prepare_all()
out, photo, sets = sys.argv[1], sys.argv[2], sys.argv[3:]
img = cv2.imread(photo)
faces = FaceTracker(video=False).detect(img)
import os
if os.environ.get('FF_OPEN'):
    for ff in faces:
        ff[[14, 87, 178, 88, 95, 317, 402, 318, 324], 1] += float(os.environ['FF_OPEN']) * np.linalg.norm(ff[263] - ff[33])
f = faces[0]
x0, y0, x1, y1 = f[:, 0].min(), f[:, 1].min(), f[:, 0].max(), f[:, 1].max()
s = max(x1 - x0, y1 - y0) * 1.7
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - s * 0.1
a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
tiles = []
for keys in sets:
    warp, _, st = keys.partition(":") if ":" in keys else ("none", "", keys)
    r = render(img, faces, FilterState(warp=warp, strength=0.9, stickers=set(k for k in st.split(",") if k)), 1.3)
    tiles.append(cv2.resize(r[b:b + int(s), a:a + int(s)], (640, 640), interpolation=cv2.INTER_AREA))
cv2.imwrite(out, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 93])
