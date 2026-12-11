"""App menu behind the app name (top left): update check and About dialog.

The update check itself lives in ``funnyfaces.updater``; this module runs it in a background thread and asks the
user. At start the check is quiet: nothing is shown unless a newer version exists. From the menu it always answers.
"""
from __future__ import annotations

import os
import threading

from PySide6.QtCore import QObject, QPoint, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QFont, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QMenu, QMessageBox, QProgressDialog,
                               QPushButton, QVBoxLayout, QWidget)

from .. import __version__, updater
from ..i18n import tr
from ..paths import asset
from .theme import icon_font, rgba, tokens, ui_font
from .widgets import _Hoverable

AUTHOR = "Thomas Sprock"
COPYRIGHT_YEAR = "2026"
CHEVRON_DOWN = ""
GLYPH_UPDATE = ""
GLYPH_INFO = ""


def _popup_style() -> str:
    """Solid Fluent-like surface for menus and dialogs (the main window itself is transparent over Mica)."""
    t = tokens()
    bg = "#2c2c2c" if t.dark else "#f9f9f9"
    hover = rgba(t.control_hover)
    return f"""
    QMenu {{ background: {bg}; border: 1px solid {rgba(t.stroke)}; border-radius: 8px; padding: 4px; }}
    QMenu::item {{ padding: 7px 28px 7px 12px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {hover}; }}
    QMenu::icon {{ padding-left: 8px; }}
    QMenu::separator {{ height: 1px; background: {rgba(t.stroke)}; margin: 4px 8px; }}
    QDialog, QMessageBox, QProgressDialog {{ background: {"#202020" if t.dark else "#f3f3f3"}; }}
    QLabel {{ background: transparent; }}
    QPushButton {{ background: {rgba(t.control)}; border: 1px solid {rgba(t.stroke)}; border-radius: 4px;
                   padding: 6px 18px; min-width: 72px; }}
    QPushButton:hover {{ background: {hover}; }}
    QPushButton:default {{ background: {t.accent.name()}; color: {t.on_accent.name()}; border: none; }}
    QProgressBar {{ background: {rgba(t.text3)}; border: none; border-radius: 2px; max-height: 4px; }}
    QProgressBar::chunk {{ background: {t.accent.name()}; border-radius: 2px; }}
    """


def _link(url: str, text: str) -> str:
    return f'<a href="{url}" style="color: {tokens().accent.name()}; text-decoration: none;">{text}</a>'


# ---------------------------------------------------------------------------------------------- About
class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("About Funny Faces"))
        self.setStyleSheet(_popup_style())
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        t = tokens()
        icon = QLabel()
        icon.setPixmap(QPixmap(asset("icon.png")).scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        icon.setAlignment(Qt.AlignTop)
        name = QLabel("Funny Faces")
        name.setFont(ui_font(20, QFont.DemiBold, display=True))
        version = QLabel(tr("Version {version}").format(version=__version__))
        version.setStyleSheet(f"color: {rgba(t.text2)};")
        about = QLabel(tr("Funny webcam photos and photo editing with face filters."))
        about.setWordWrap(True)
        rights = QLabel(f"© {COPYRIGHT_YEAR} {AUTHOR}<br>"
                        + tr("Free software under the {license}.").format(
                            license=_link(updater.LICENSE_URL, tr("MIT License"))))
        repo = QLabel(_link(updater.REPO_URL, tr("Source code on GitHub")))
        for lab in (rights, repo):
            lab.setTextFormat(Qt.RichText)
            lab.setOpenExternalLinks(True)
            lab.setTextInteractionFlags(Qt.TextBrowserInteraction)
        close = QPushButton(tr("Close"))
        close.setDefault(True)
        close.clicked.connect(self.accept)

        text = QVBoxLayout()
        text.setSpacing(4)
        text.addWidget(name)
        text.addWidget(version)
        text.addSpacing(10)
        text.addWidget(about)
        text.addSpacing(10)
        text.addWidget(rights)
        text.addSpacing(4)
        text.addWidget(repo)
        top = QHBoxLayout()
        top.setSpacing(20)
        top.addWidget(icon)
        top.addLayout(text, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(close)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 24, 24, 20)
        v.setSpacing(20)
        v.addLayout(top)
        v.addLayout(buttons)
        self.setFixedWidth(420)


# ---------------------------------------------------------------------------------------------- updates
class Updates(QObject):
    """Checks for updates in the background and asks the user; installs on request."""

    _found = Signal(object, bool)       # Release or None, quiet
    _failed = Signal(bool)              # quiet
    _progress = Signal(int, int)
    _downloaded = Signal(object)        # Path or None (cancelled)
    _download_failed = Signal(str)

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.window = window
        self._busy = False
        self._cancel = False
        self._dialog: QProgressDialog | None = None
        self._found.connect(self._on_found)
        self._failed.connect(self._on_failed)
        self._progress.connect(self._on_progress)
        self._downloaded.connect(self._on_downloaded)
        self._download_failed.connect(self._on_download_failed)

    # ---- check
    def check_at_start(self):
        """Quiet check at start: only installed copies, and only says something if there is a newer version."""
        if os.environ.get("FUNNYFACES_NO_UPDATE_CHECK") or not updater.can_install():
            return
        self.check(quiet=True)

    def check(self, quiet: bool = False):
        if self._busy:
            return
        self._busy = True
        if not quiet:
            QApplication.setOverrideCursor(Qt.BusyCursor)

        def work():
            try:
                self._found.emit(updater.check(), quiet)
            except Exception:
                self._failed.emit(quiet)

        threading.Thread(target=work, name="update-check", daemon=True).start()

    def _restore_cursor(self, quiet: bool):
        if not quiet:
            QApplication.restoreOverrideCursor()

    def _box(self, icon, title: str, text: str) -> QMessageBox:
        box = QMessageBox(icon, title, text, QMessageBox.NoButton, self.window)
        box.setStyleSheet(_popup_style())
        box.setTextFormat(Qt.RichText)
        return box

    def _on_failed(self, quiet: bool):
        self._busy = False
        self._restore_cursor(quiet)
        if not quiet:
            box = self._box(QMessageBox.Warning, tr("Check for updates"),
                            tr("Could not reach GitHub. Check your internet connection and try again."))
            box.addButton(tr("OK"), QMessageBox.AcceptRole)
            box.exec()

    def _on_found(self, rel: updater.Release | None, quiet: bool):
        self._restore_cursor(quiet)
        if rel is None:
            self._busy = False
            if not quiet:
                box = self._box(QMessageBox.Information, tr("Check for updates"),
                                tr("Funny Faces is up to date (version {version}).").format(version=__version__))
                box.addButton(tr("OK"), QMessageBox.AcceptRole)
                box.exec()
            return
        installable = updater.can_install() and bool(rel.setup_url and rel.sha256_url)
        text = (tr("Version {new} of Funny Faces is available. You have version {current}.").format(
                    new=rel.version, current=__version__)
                + "<br><br>" + _link(rel.url, tr("What is new?")) + "<br><br>"
                + (tr("Update now? Funny Faces closes and starts again when the update is installed.")
                   if installable else tr("Open the download page?")))
        box = self._box(QMessageBox.Question, tr("Update available"), text)
        box.findChild(QLabel, "qt_msgbox_label").setOpenExternalLinks(True)
        yes = box.addButton(tr("Update") if installable else tr("Open page"), QMessageBox.AcceptRole)
        box.addButton(tr("Later"), QMessageBox.RejectRole)
        box.setDefaultButton(yes)
        box.exec()
        if box.clickedButton() is not yes:
            self._busy = False
            return
        if installable:
            self._download(rel)
        else:
            self._busy = False
            QDesktopServices.openUrl(QUrl(rel.url))

    # ---- download and install
    def _download(self, rel: updater.Release):
        self._cancel = False
        dlg = QProgressDialog(tr("Downloading version {version} …").format(version=rel.version), tr("Cancel"),
                              0, 0, self.window)
        dlg.setWindowTitle(tr("Update"))
        dlg.setStyleSheet(_popup_style())
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.canceled.connect(self._on_cancel)
        dlg.show()
        self._dialog = dlg

        def progress(done: int, total: int) -> bool:
            self._progress.emit(done, total)
            return not self._cancel

        def work():
            try:
                self._downloaded.emit(updater.download(rel, progress))
            except Exception as e:
                self._download_failed.emit(str(e))

        threading.Thread(target=work, name="update-download", daemon=True).start()

    def _on_cancel(self):
        self._cancel = True

    def _on_progress(self, done: int, total: int):
        if self._dialog and total > 0:
            self._dialog.setMaximum(1000)
            self._dialog.setValue(int(done * 1000 / total))

    def _close_dialog(self):
        if self._dialog:
            self._dialog.canceled.disconnect(self._on_cancel)
            self._dialog.close()
            self._dialog.deleteLater()
            self._dialog = None

    def _on_download_failed(self, msg: str):
        self._close_dialog()
        self._busy = False
        box = self._box(QMessageBox.Warning, tr("Update"),
                        tr("The update could not be downloaded. Please try again later.")
                        + f"<br><br><small>{msg}</small>")
        box.addButton(tr("OK"), QMessageBox.AcceptRole)
        box.exec()

    def _on_downloaded(self, setup):
        self._close_dialog()
        self._busy = False
        if setup is None:  # cancelled
            return
        try:
            updater.run_setup(setup)
        except Exception as e:
            self._on_download_failed(str(e))
            return
        # The setup waits for the app to close (CloseApplications) and starts the new version afterwards.
        self.window.close()
        QApplication.quit()


# ---------------------------------------------------------------------------------------------- menu button
class AppMenuButton(_Hoverable):
    """App icon and name in the top left corner; a click opens the app menu."""

    def __init__(self, updates: Updates, parent=None):
        super().__init__(parent)
        self.updates = updates
        self.setToolTip(tr("Menu"))
        self._icon = QPixmap(asset("icon.png")).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._icon.setDevicePixelRatio(2)
        self._font = ui_font(14, display=True)
        from PySide6.QtGui import QFontMetrics

        self._text_w = QFontMetrics(self._font).horizontalAdvance("Funny Faces")
        self.setFixedSize(8 + 20 + 8 + self._text_w + 8 + 12 + 10, 36)
        self.menu = QMenu(self)
        self.menu.setStyleSheet(_popup_style())
        self.menu.setAttribute(Qt.WA_TranslucentBackground)
        self.menu.setWindowFlag(Qt.FramelessWindowHint)
        act_update = QAction(tr("Check for updates …"), self.menu)
        act_update.triggered.connect(lambda: self.updates.check(quiet=False))
        act_about = QAction(tr("About Funny Faces"), self.menu)
        act_about.triggered.connect(self.show_about)
        self.menu.addAction(act_update)
        self.menu.addSeparator()
        self.menu.addAction(act_about)
        self.clicked.connect(self.open_menu)

    def open_menu(self):
        self.setDown(True)
        self.menu.exec(self.mapToGlobal(QPoint(0, self.height() + 4)))
        self.setDown(False)
        self._hover = False
        self.update()

    def show_about(self):
        AboutDialog(self.window()).exec()

    def paintEvent(self, e):
        t = tokens()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        if self._hover or self.isDown():
            p.setPen(Qt.NoPen)
            p.setBrush(t.control_hover)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        p.drawPixmap(8, (self.height() - 20) // 2, self._icon)
        p.setPen(t.text)
        p.setFont(self._font)
        x = 8 + 20 + 8
        p.drawText(QRectF(x, 0, self._text_w + 2, self.height()), Qt.AlignVCenter | Qt.AlignLeft, "Funny Faces")
        p.setPen(t.text2)
        p.setFont(icon_font(10))
        p.drawText(QRectF(x + self._text_w + 8, 0, 12, self.height()), Qt.AlignCenter, CHEVRON_DOWN)
