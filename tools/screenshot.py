"""Dev tool: starts the app window, applies a filter preset, grabs a screenshot and exits.

Usage: python tools/screenshot.py <out.png> [SPEC] [page] [photo]
SPEC is a comma separated list like  warp=big_eyes,color=comic,stickers=crown+sunglasses,mask=tiger,magic=ghost,
backdrop=space,frame=gold  ("-" for no filter); page is the category tab to show (0 = warp ... 6 = frames).
Set FUNNYFACES_FAKE_CAM=<image> to simulate a webcam. Set FF_GRAB=qt if the screen is locked or remote:
Qt then paints the window itself (without title bar and Mica).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


def main():
    out = sys.argv[1]
    spec = dict(part.split("=", 1) for part in (sys.argv[2] if len(sys.argv) > 2 else "-").split(",") if "=" in part)
    page = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    photo = sys.argv[4] if len(sys.argv) > 4 else None

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setFont(QFont("Segoe UI", 10))
    from funnyfaces.backdrops import BACKDROPS
    from funnyfaces.colors import COLORS
    from funnyfaces.frames import FRAMES
    from funnyfaces.magic import MAGICS
    from funnyfaces.masks import MASKS
    from funnyfaces.stickers import STICKERS, prepare_all
    from funnyfaces.ui import main_window
    from funnyfaces.ui.main_window import MainWindow
    from funnyfaces.ui.theme import stylesheet, tokens
    from funnyfaces.warps import WARPS

    app.setStyleSheet(stylesheet(tokens()))
    prepare_all()
    if os.environ.get("FF_GRAB") == "qt":  # Qt cannot paint the Mica backdrop, use the solid background
        main_window.apply_mica = lambda widget, dark: False
    w = MainWindow()
    w.show()

    def setup():
        if photo:
            w.open_photo(photo)
        for name, items, chips in (("warp", WARPS, w.warp_chips), ("color", COLORS, w.color_chips),
                                   ("mask", MASKS, w.mask_chips), ("magic", MAGICS, w.magic_chips),
                                   ("backdrop", BACKDROPS, w.backdrop_chips), ("frame", FRAMES, w.frame_chips)):
            if name in spec:
                chips[[x.key for x in items].index(spec[name])].click()
        keys = [s.key for s in STICKERS]
        for s in spec.get("stickers", "").split("+"):
            if s:
                w.sticker_chips[keys.index(s)].click()
        w.set_page(page)

    def shoot():
        shot = None
        if os.environ.get("FF_GRAB") != "qt":
            try:
                from PIL import ImageGrab
                g = w.frameGeometry()
                r = w.devicePixelRatioF()
                shot = ImageGrab.grab(bbox=(int(g.x() * r), int(g.y() * r), int((g.x() + g.width()) * r),
                                            int((g.y() + g.height()) * r)), all_screens=True)
            except Exception:
                shot = None
        if shot is None or shot.getbbox() is None:  # locked or remote screen: let Qt paint the window
            w.grab().save(out)
        else:
            shot.save(out)
        print("saved", out)
        w.close()
        app.quit()

    QTimer.singleShot(300, setup)
    QTimer.singleShot(5000, shoot)
    app.exec()


if __name__ == "__main__":
    main()
