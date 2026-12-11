"""Locations of bundled assets and user output, also when frozen by PyInstaller."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def base_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "funnyfaces"
    return Path(__file__).resolve().parent


def asset(name: str) -> str:
    return str(base_dir() / "assets" / name)


def output_dir() -> Path:
    try:
        from PySide6.QtCore import QStandardPaths

        pictures = Path(QStandardPaths.writableLocation(QStandardPaths.PicturesLocation))
    except Exception:
        pictures = Path(os.environ.get("USERPROFILE", Path.home())) / "Pictures"
    d = pictures / "Funny Faces"
    d.mkdir(parents=True, exist_ok=True)
    return d
