"""Looks for a newer release on GitHub and installs it.

The check asks the GitHub releases API for the latest published release (drafts and pre-releases are not
included) and compares its tag ``vX.Y.Z`` with ``__version__``. It runs in a background thread and fails silently,
so starting the app offline costs nothing.

Installing downloads ``FunnyFaces-Setup.exe`` from the release, checks it against the published
``FunnyFaces-Setup.exe.sha256``, starts it silently in the same install mode as the running copy (for the current
user or for all users) and lets the app quit. The setup closes the old version, replaces it and, because of
``/LAUNCH``, starts the new one (see installer/FunnyFaces.iss).

Set FUNNYFACES_NO_UPDATE_CHECK=1 to skip the check at start.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import __version__

REPO = "t11z/funnyfaces"
REPO_URL = f"https://github.com/{REPO}"
RELEASES_URL = f"{REPO_URL}/releases"
LICENSE_URL = f"{REPO_URL}/blob/main/LICENSE"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
SETUP_ASSET = "FunnyFaces-Setup.exe"
TIMEOUT = 10
# Downloads are only accepted from GitHub's own hosts.
_TRUSTED_HOSTS = re.compile(r"^https://(github\.com|objects\.githubusercontent\.com|"
                            r"release-assets\.githubusercontent\.com)/")


@dataclass
class Release:
    version: str        # "1.2.3"
    url: str            # release page
    setup_url: str      # installer download, "" if the release has none
    sha256_url: str     # checksum file, "" if the release has none
    notes: str = ""


def parse_version(text: str) -> tuple[int, ...] | None:
    """(1, 2, 3) for "v1.2.3" or "1.2.3"; None if it is not a plain release version."""
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", text.strip())
    return tuple(int(x) for x in m.groups()) if m else None


def is_newer(candidate: str, current: str = __version__) -> bool:
    new, cur = parse_version(candidate), parse_version(current)
    return bool(new and cur and new > cur)


def parse_release(data: dict) -> Release | None:
    """The release described by the API's JSON, or None if it is a draft, pre-release or has no version tag."""
    if data.get("draft") or data.get("prerelease"):
        return None
    tag = str(data.get("tag_name", ""))
    if not parse_version(tag):
        return None
    assets = {a.get("name"): a.get("browser_download_url", "") for a in data.get("assets") or []}
    return Release(version=tag.lstrip("v"), url=str(data.get("html_url") or RELEASES_URL),
                   setup_url=assets.get(SETUP_ASSET, ""), sha256_url=assets.get(SETUP_ASSET + ".sha256", ""),
                   notes=str(data.get("body") or ""))


def _get(url: str, accept: str = "application/octet-stream"):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": f"FunnyFaces/{__version__}"})
    return urllib.request.urlopen(req, timeout=TIMEOUT)


def latest_release() -> Release | None:
    """The latest release on GitHub, None if there is none yet. Raises OSError (or a subclass) if GitHub cannot
    be reached."""
    try:
        with _get(API_LATEST, "application/vnd.github+json") as r:
            return parse_release(json.load(r))
    except urllib.error.HTTPError as e:
        if e.code == 404:  # no published release
            return None
        raise


def check() -> Release | None:
    """The latest release if it is newer than this version, otherwise None. Raises on network errors."""
    rel = latest_release()
    return rel if rel and is_newer(rel.version) else None


# ---------------------------------------------------------------------------------------------- install
def install_dir() -> Path | None:
    """Folder of the installed app, or None when running from source or from a folder without the setup's
    uninstaller (then an update cannot be installed automatically)."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return None
    d = Path(sys.executable).resolve().parent
    return d if any(d.glob("unins*.exe")) else None


def can_install() -> bool:
    return install_dir() is not None


def _for_all_users(app_dir: Path) -> bool:
    """True if the app is installed for all users (Program Files), False for a per-user install, which the setup
    puts below %LOCALAPPDATA% (os.access cannot tell: on Windows it ignores folder permissions)."""
    local = os.environ.get("LOCALAPPDATA")
    if local:
        try:
            app_dir.resolve().relative_to(Path(local).resolve())
            return False
        except ValueError:
            pass
    return True


def setup_arguments(app_dir: Path) -> list[str]:
    mode = "/ALLUSERS" if _for_all_users(app_dir) else "/CURRENTUSER"
    return ["/SILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS", mode, "/LAUNCH"]


def _sha256_from(text: str) -> str:
    m = re.search(r"\b[0-9a-fA-F]{64}\b", text)
    if not m:
        raise ValueError("no checksum in the .sha256 file")
    return m.group(0).lower()


def download(rel: Release, progress: Callable[[int, int], bool] | None = None) -> Path | None:
    """Downloads and verifies the installer. ``progress(done, total)`` may return False to cancel; then the
    result is None. Raises OSError or ValueError if the download fails or the checksum does not match."""
    for url in (rel.setup_url, rel.sha256_url):
        if not _TRUSTED_HOSTS.match(url):
            raise ValueError(f"unexpected download location: {url!r}")
    with _get(rel.sha256_url) as r:
        expected = _sha256_from(r.read(4096).decode("ascii", "replace"))
    folder = Path(tempfile.mkdtemp(prefix="FunnyFaces-update-"))
    target = folder / SETUP_ASSET
    h = hashlib.sha256()
    with _get(rel.setup_url) as r, open(target, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(256 * 1024):
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if progress and progress(done, total) is False:
                f.close()
                target.unlink(missing_ok=True)
                return None
    if h.hexdigest() != expected:
        target.unlink(missing_ok=True)
        raise ValueError("checksum mismatch")
    return target


def run_setup(setup: Path) -> None:
    """Starts the downloaded setup detached from this process. The caller quits the app right after."""
    app_dir = install_dir()
    if app_dir is None:
        raise RuntimeError("not an installed copy")
    # ShellExecute instead of subprocess: a setup for all users needs the UAC prompt (runas).
    import ctypes

    params = subprocess.list2cmdline(setup_arguments(app_dir))
    ok = ctypes.windll.shell32.ShellExecuteW(None, "open", str(setup), params, str(setup.parent), 1)
    if ok <= 32:
        raise OSError(f"ShellExecute failed ({ok})")
