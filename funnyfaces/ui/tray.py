"""Icon in the notification area (system tray) while the app runs.

Windows 11 puts new tray icons into the hidden overflow menu. On the first start the icon is therefore pinned to
the visible part of the taskbar once; if the user hides it again later, that choice is kept."""
from __future__ import annotations

import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from ..i18n import tr
from ..paths import asset

_OWN_KEY = r"Software\FunnyFaces"
_NOTIFY_KEY = r"Control Panel\NotifyIconSettings"


def _pin_once() -> bool | None:
    """Marks this exe's tray icon as visible (Windows 11). True: pinned now, False: done before or not possible,
    None: Windows has not registered the icon yet, try again later."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return False  # from source the icon belongs to python.exe, leave that alone
    try:
        import winreg

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _OWN_KEY) as own:
            try:
                if winreg.QueryValueEx(own, "TrayIconPinned")[0]:
                    return False
            except FileNotFoundError:
                pass
            exe = sys.executable.lower()
            try:
                root = winreg.OpenKey(winreg.HKEY_CURRENT_USER, _NOTIFY_KEY)
            except FileNotFoundError:
                return False  # Windows 10: no such setting, icons are managed differently
            with root:
                i = 0
                while True:
                    try:
                        name = winreg.EnumKey(root, i)
                    except OSError:
                        return None
                    i += 1
                    with winreg.OpenKey(root, name, 0, winreg.KEY_READ | winreg.KEY_SET_VALUE) as k:
                        try:
                            path = str(winreg.QueryValueEx(k, "ExecutablePath")[0]).lower()
                        except FileNotFoundError:
                            continue
                        if path == exe:
                            winreg.SetValueEx(k, "IsPromoted", 0, winreg.REG_DWORD, 1)
                            winreg.SetValueEx(own, "TrayIconPinned", 0, winreg.REG_DWORD, 1)
                            return True
    except OSError:
        return False


class TrayIcon(QSystemTrayIcon):
    def __init__(self, window):
        super().__init__(QIcon(asset("icon.ico")), window)
        self.window = window
        self.setToolTip("Funny Faces")
        menu = QMenu(window)
        show = QAction(tr("Show Funny Faces"), menu)
        show.triggered.connect(self.show_window)
        quit_ = QAction(tr("Quit"), menu)
        quit_.triggered.connect(window.close)
        menu.addAction(show)
        menu.addSeparator()
        menu.addAction(quit_)
        self.setContextMenu(menu)
        self.activated.connect(self._on_activated)
        self._tries = 0
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.show()
            QTimer.singleShot(1500, self._pin)

    def _on_activated(self, reason):
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.show_window()

    def show_window(self):
        w = self.window
        if w.isMinimized():
            w.showNormal()
        w.show()
        w.raise_()
        w.activateWindow()

    def _pin(self):
        done = _pin_once()
        if done is None and self._tries < 10:  # Explorer registers new icons with a short delay
            self._tries += 1
            QTimer.singleShot(2000, self._pin)
        elif done:
            # Explorer applies the setting when the icon is added again
            self.hide()
            self.show()
