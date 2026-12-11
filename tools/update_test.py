"""Tests the update logic without GitHub: version comparison, release parsing, download and checksum check
(against a local web server) and the setup arguments.  Usage: python tools/update_test.py [--online]

--online also asks the real GitHub API for the latest release."""
import hashlib
import http.server
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from funnyfaces import __version__, updater  # noqa: E402


def release_json(tag, base, **extra):
    return {"tag_name": tag, "html_url": "https://github.com/t11z/funnyfaces/releases/tag/" + tag, "draft": False,
            "prerelease": False, "body": "notes",
            "assets": [{"name": "FunnyFaces-Setup.exe", "browser_download_url": base + "/FunnyFaces-Setup.exe"},
                       {"name": "FunnyFaces-Setup.exe.sha256",
                        "browser_download_url": base + "/FunnyFaces-Setup.exe.sha256"}], **extra}


def main():
    # versions
    assert updater.parse_version("v1.2.3") == (1, 2, 3)
    assert updater.parse_version("0.10.0") == (0, 10, 0)
    assert updater.parse_version("v1.2.3-rc1") is None
    assert updater.parse_version("funnyfaces-v1.2.3") is None
    assert updater.is_newer("v0.10.0", "0.9.9")
    assert updater.is_newer("1.0.0", "0.99.99")
    assert not updater.is_newer("v0.1.0", "0.1.0")
    assert not updater.is_newer("v0.0.9", "0.1.0")
    assert not updater.is_newer("garbage", "0.1.0")

    # releases
    gh = "https://github.com/t11z/funnyfaces/releases/download/v9.0.0"
    rel = updater.parse_release(release_json("v9.0.0", gh))
    assert rel and rel.version == "9.0.0" and rel.setup_url.endswith("/FunnyFaces-Setup.exe")
    assert rel.sha256_url.endswith(".sha256")
    assert updater.parse_release(release_json("v9.0.0", gh, draft=True)) is None
    assert updater.parse_release(release_json("v9.0.0", gh, prerelease=True)) is None
    bare = updater.parse_release({**release_json("v9.0.0", gh), "assets": []})
    assert bare and bare.setup_url == "" and bare.sha256_url == ""

    # checksum file as written by the release workflow
    h = "ab" * 32
    assert updater._sha256_from(f"{h}  FunnyFaces-Setup.exe\r\n") == h
    assert updater._sha256_from(h.upper()) == h

    # downloads only from GitHub
    try:
        updater.download(updater.parse_release(release_json("v9.0.0", "https://example.com")))
        raise AssertionError("download from a foreign host was accepted")
    except ValueError:
        pass

    # download and verify against a local server
    payload = bytes(range(256)) * 4096  # 1 MiB
    files = {"/FunnyFaces-Setup.exe": payload,
             "/FunnyFaces-Setup.exe.sha256": f"{hashlib.sha256(payload).hexdigest()}  FunnyFaces-Setup.exe\n".encode(),
             "/bad/FunnyFaces-Setup.exe": payload,
             "/bad/FunnyFaces-Setup.exe.sha256": ("0" * 64).encode()}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = files.get(self.path)
            self.send_response(200 if body else 404)
            self.send_header("Content-Length", str(len(body or b"")))
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    trusted = updater._TRUSTED_HOSTS
    updater._TRUSTED_HOSTS = re.compile(re.escape(base) + "/")
    try:
        seen = []
        path = updater.download(updater.parse_release(release_json("v9.0.0", base)),
                                lambda d, t: seen.append((d, t)) or True)
        assert path and path.read_bytes() == payload and seen[-1] == (len(payload), len(payload))
        path.unlink()
        assert updater.download(updater.parse_release(release_json("v9.0.0", base)), lambda d, t: False) is None
        try:
            updater.download(updater.parse_release(release_json("v9.0.0", base + "/bad")))
            raise AssertionError("checksum mismatch not detected")
        except ValueError:
            pass
    finally:
        updater._TRUSTED_HOSTS = trusted
        srv.shutdown()

    # setup arguments follow the install mode of the running copy
    import os
    local = Path(os.environ.setdefault("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    args = updater.setup_arguments(local / "Programs" / "Funny Faces")
    assert "/CURRENTUSER" in args and "/LAUNCH" in args and "/SILENT" in args, args
    print("update logic OK")

    if "--online" in sys.argv:
        latest = updater.latest_release()
        print(f"latest release on GitHub: {latest.version if latest else 'none'}, running {__version__}, "
              f"newer: {bool(latest and updater.is_newer(latest.version))}")


if __name__ == "__main__":
    main()
