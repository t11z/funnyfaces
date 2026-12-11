"""Application entry point."""
from __future__ import annotations

import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import QApplication

from .paths import asset


def main() -> int:
    if sys.platform == "win32":
        try:  # own taskbar icon instead of the Python one
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FunnyFaces.App")
        except Exception:
            pass
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("Funny Faces")
    app.setFont(QFont("Segoe UI Variable Text", 10))
    app.setWindowIcon(QIcon(asset("icon.ico")))

    from .stickers import prepare_all
    from .ui.main_window import MainWindow
    from .ui.theme import stylesheet, tokens

    app.setStyleSheet(stylesheet(tokens()))
    prepare_all()
    win = MainWindow()
    win.show()
    from .ui.tray import TrayIcon

    tray = TrayIcon(win)
    app.aboutToQuit.connect(tray.hide)
    if len(sys.argv) > 1:
        win.open_photo(sys.argv[1])
    # look for a newer release once the window is up; silent when offline or up to date
    QTimer.singleShot(3000, win.updates.check_at_start)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
