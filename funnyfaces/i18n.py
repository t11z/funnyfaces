"""Translations of the user interface.

English is the source language: the code calls ``tr("English text")``. Every other language is a file
``assets/lang/<code>.json`` that maps the English text to its translation; missing entries stay English.
The language follows the Windows display language; set FUNNYFACES_LANG (for example ``de``) to override it.
"""
from __future__ import annotations

import json
import locale
import os
import sys
from pathlib import Path

from .paths import asset

_table: dict[str, str] | None = None
_lang = "en"


def available() -> list[str]:
    return ["en"] + sorted(p.stem for p in Path(asset("lang")).glob("*.json"))


def system_language() -> str:
    """Two-letter code of the user's display language, "en" if unknown."""
    name = os.environ.get("FUNNYFACES_LANG", "")
    if not name and sys.platform == "win32":
        try:
            import ctypes

            buf = ctypes.create_unicode_buffer(85)
            if ctypes.windll.kernel32.GetUserDefaultLocaleName(buf, len(buf)):
                name = buf.value
        except Exception:
            pass
    if not name:
        try:
            name = locale.getlocale()[0] or ""
        except Exception:
            name = ""
    return name.replace("_", "-").split("-")[0].lower() or "en"


def set_language(code: str | None = None) -> str:
    """Loads a language (default: the system's) and returns the code that is now active."""
    global _table, _lang
    code = (code or system_language()).lower()
    _table, _lang = {}, "en"
    path = Path(asset("lang")) / f"{code}.json"
    if code != "en" and path.is_file():
        try:
            _table = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if v}
            _lang = code
        except Exception:
            _table = {}
    return _lang


def language() -> str:
    if _table is None:
        set_language()
    return _lang


def tr(text: str) -> str:
    """The text in the active language, or the English text itself."""
    if _table is None:
        set_language()
    return _table.get(text, text)
