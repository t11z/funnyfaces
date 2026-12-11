"""Dev tool: renders filter combinations on a photo, side by side.

Usage: python tools/preview.py <out.jpg> <photo> [--plate plate.jpg] [--t 1.3] [--frames 1] [--crop] SPEC [SPEC ...]
SPEC is a comma separated list of field=value for FilterState, for example
    mask=tiger   magic=ghost,stickers=crown+sunglasses   backdrop=space,frame=gold
--plate gives the "clean plate" (the background without the person) for ghost, cloak and invisible head.
--frames N renders N consecutive frames (1/30 s apart) like the live view and shows the last one.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

from funnyfaces.context import Context  # noqa: E402
from funnyfaces.render import FilterState, render  # noqa: E402
from funnyfaces.stickers import prepare_all  # noqa: E402
from funnyfaces.tracker import FaceTracker  # noqa: E402


def main():
    args = sys.argv[1:]
    opts = {"--plate": None, "--t": "1.3", "--frames": "1", "--open": "0", "--height": "720"}
    for o in list(opts):
        if o in args:
            i = args.index(o)
            opts[o] = args[i + 1]
            del args[i:i + 2]
    crop = "--crop" in args
    live = "--live" in args
    args = [a for a in args if a not in ("--crop", "--live")]
    out, photo, specs = args[0], args[1], args[2:]
    app = QGuiApplication(sys.argv[:1])  # noqa: F841 - QPainter needs it
    prepare_all()
    img = cv2.imread(photo)
    tracker = FaceTracker(video=False)
    faces = tracker.detect(img)
    blend = tracker.blend
    tracker.close()
    if float(opts["--open"]):
        for f in faces:
            f[[14, 87, 178, 88, 95, 317, 402, 318, 324], 1] += float(opts["--open"]) * np.linalg.norm(f[263] - f[33])
    tiles = []
    for spec in specs:
        st = FilterState(mirror=False)
        for part in spec.split(","):
            k, _, v = part.partition("=")
            if k == "stickers":
                st.stickers = set(v.split("+"))
            elif k == "strength":
                st.strength = float(v)
            elif k:
                setattr(st, k, v)
        ctx = Context(live=live or int(opts["--frames"]) > 1)
        if not ctx.live:
            ctx.set_expressions(blend)
        if opts["--plate"]:
            ctx.set_plate(cv2.imread(opts["--plate"]))
        n = int(opts["--frames"])
        t0 = time.perf_counter()
        for i in range(n):
            res = render(img, faces, st, float(opts["--t"]) + (i - n + 1) / 30, ctx)
        print(f"{(time.perf_counter() - t0) / n * 1000:6.1f} ms  {spec}")
        ctx.close()
        if crop and faces:
            f = faces[0]
            x0, y0, x1, y1 = f[:, 0].min(), f[:, 1].min(), f[:, 0].max(), f[:, 1].max()
            s = max(x1 - x0, y1 - y0) * 2.0
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - s * 0.08
            a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
            res = res[b:b + int(s), a:a + int(s)]
        hh = int(opts["--height"])
        tiles.append(cv2.resize(res, (int(res.shape[1] * hh / res.shape[0]), hh), interpolation=cv2.INTER_AREA))
    cv2.imwrite(out, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
