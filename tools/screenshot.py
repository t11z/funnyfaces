"""Dev tool: starts the app window, applies a filter preset, grabs a screenshot and exits.

Usage: python tools/screenshot.py <out.png> [warp] [color] [sticker,sticker] [page] [photo]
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
    warp = sys.argv[2] if len(sys.argv) > 2 else "none"
    color = sys.argv[3] if len(sys.argv) > 3 else "none"
    stickers = [s for s in (sys.argv[4] if len(sys.argv) > 4 else "").split(",") if s]
    page = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    photo = sys.argv[6] if len(sys.argv) > 6 else None

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setFont(QFont("Segoe UI", 10))
    from funnyfaces.colors import COLORS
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
        wi = [x.key for x in WARPS].index(warp)
        ci = [x.key for x in COLORS].index(color)
        w.warp_chips[wi].click()
        w.color_chips[ci].click()
        keys = [s.key for s in STICKERS]
        for s in stickers:
            w.sticker_chips[keys.index(s)].click()
        w.set_page(page)

    def shoot():
        from PIL import ImageGrab
        g = w.frameGeometry()
        r = w.devicePixelRatioF()
        shot = ImageGrab.grab(bbox=(int(g.x() * r), int(g.y() * r), int((g.x() + g.width()) * r), int((g.y() + g.height()) * r)), all_screens=True)
        if shot.getbbox() is None or os.environ.get("FF_GRAB") == "qt":  # locked or remote screen: let Qt paint the window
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
