"""Windows 11 look: light/dark tokens following the system, accent color, Mica backdrop."""
from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication

ICON_FONT = "Segoe Fluent Icons"
ICON_FALLBACK = "Segoe MDL2 Assets"


class Glyph:
    CAMERA = ""
    PHOTO = ""
    OPEN = ""
    FOLDER = ""
    TIMER = ""
    MIRROR = ""
    SHUFFLE = ""
    RESET = ""
    SAVE = ""
    VIDEO = ""
    BACKGROUND = ""


@dataclass
class Tokens:
    dark: bool
    accent: QColor
    on_accent: QColor
    text: QColor
    text2: QColor
    text3: QColor
    layer: QColor        # card / panel on top of Mica
    control: QColor      # subtle control fill
    control_hover: QColor
    stroke: QColor
    fallback_bg: QColor  # window background when Mica is unavailable
    stage: QColor        # preview background


def _accent_palette():
    """Windows accent shades (Light3..Dark3) from the registry, or None."""
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\Accent") as k:
            data, _ = winreg.QueryValueEx(k, "AccentPalette")
        return [QColor(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]) for i in range(7)]
    except Exception:
        return None


def is_dark() -> bool:
    try:
        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:
        return True


def make_tokens() -> Tokens:
    dark = is_dark()
    pal = _accent_palette()
    if dark:
        accent = pal[1] if pal else QColor("#4cc2ff")
        return Tokens(True, accent, QColor("#000000"), QColor(255, 255, 255), QColor(255, 255, 255, 200),
                      QColor(255, 255, 255, 135), QColor(255, 255, 255, 13), QColor(255, 255, 255, 15),
                      QColor(255, 255, 255, 24), QColor(255, 255, 255, 20), QColor("#202020"),
                      QColor(0, 0, 0, 90))
    accent = pal[4] if pal else QColor("#005fb8")
    return Tokens(False, accent, QColor("#ffffff"), QColor(0, 0, 0, 228), QColor(0, 0, 0, 158),
                  QColor(0, 0, 0, 114), QColor(255, 255, 255, 178), QColor(255, 255, 255, 178),
                  QColor(249, 249, 249, 128), QColor(0, 0, 0, 15), QColor("#f3f3f3"),
                  QColor(0, 0, 0, 14))


T: Tokens | None = None


def tokens() -> Tokens:
    global T
    if T is None:
        T = make_tokens()
    return T


def icon_font(px: int) -> QFont:
    f = QFont(ICON_FONT)
    f.setFamilies([ICON_FONT, ICON_FALLBACK])
    f.setPixelSize(px)
    return f


def ui_font(px: int, weight=QFont.Normal, display=False) -> QFont:
    fam = "Segoe UI Variable Display" if display else "Segoe UI Variable Text"
    f = QFont(fam)
    f.setFamilies([fam, "Segoe UI"])
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


def mica_supported() -> bool:
    return sys.platform == "win32" and sys.getwindowsversion().build >= 22000


def apply_mica(widget, dark: bool) -> bool:
    """Turns on the Mica backdrop and dark title bar. The widget needs WA_TranslucentBackground."""
    if sys.platform != "win32":
        return False
    try:
        hwnd = int(widget.winId())
        dwm = ctypes.windll.dwmapi
        val = ctypes.c_int(1 if dark else 0)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), 4)  # immersive dark mode
        if not mica_supported():
            return False

        class MARGINS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_int), ("r", ctypes.c_int), ("t", ctypes.c_int), ("b", ctypes.c_int)]

        m = MARGINS(-1, -1, -1, -1)
        dwm.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(m))
        backdrop = ctypes.c_int(2)  # DWMSBT_MAINWINDOW (Mica)
        return dwm.DwmSetWindowAttribute(hwnd, 38, ctypes.byref(backdrop), 4) == 0
    except Exception:
        return False


def rgba(c: QColor) -> str:
    return f"rgba({c.red()},{c.green()},{c.blue()},{c.alpha()})"


def stylesheet(t: Tokens) -> str:
    return f"""
    * {{ font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 14px; color: {rgba(t.text)}; }}
    QToolTip {{ background: {'#2c2c2c' if t.dark else '#f9f9f9'}; color: {rgba(t.text)};
               border: 1px solid {rgba(t.stroke)}; padding: 6px 8px; border-radius: 6px; }}
    QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
    QScrollBar:horizontal {{ background: transparent; height: 6px; margin: 0 8px; }}
    QScrollBar::handle:horizontal {{ background: {rgba(t.text3)}; border-radius: 3px; min-width: 40px; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ width: 0; background: none; }}
    QSlider::groove:horizontal {{ height: 4px; background: {rgba(t.text3)}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {t.accent.name()}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: {t.accent.name()}; width: 12px; height: 12px; margin: -8px 0;
        border-radius: 10px; border: 4px solid {'#454545' if t.dark else '#ffffff'}; }}
    QSlider::handle:horizontal:hover {{ border-width: 3px; }}
    """
