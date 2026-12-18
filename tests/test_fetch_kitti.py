"""scripts/fetch_kitti.py against a fake drive zip on a local server (no KITTI data, no network)."""

import importlib.util
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("fetch_kitti", Path(__file__).parents[1] / "scripts" / "fetch_kitti.py")
fk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fk)

DRIVE = "2011_01_02_drive_0003"
ROOT = f"2011_01_02/{DRIVE}_extract"
N = 300


@pytest.fixture
def server(tmp_path):
    path = tmp_path / "drive.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(f"{ROOT}/image_00/data/0000000000.png", bytes(6_000_000))
        for i in range(N):
            z.writestr(f"{ROOT}/oxts/data/{i:010d}.txt", f"{i} " * 30)
        z.writestr(f"{ROOT}/oxts/dataformat.txt", "format")
        z.writestr(f"{ROOT}/oxts/timestamps.txt", "times")
        z.writestr(f"{ROOT}/oxts/data/../../../evil.txt", "no")
        z.writestr(f"{ROOT}/velodyne_points/data/0000000000.txt", bytes(6_000_000))
    blob = path.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        ranges = True

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()

        def do_GET(self):
            m = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            body = blob[int(m[1]) : int(m[2]) + 1] if self.ranges else b"x"
            self.send_response(206 if self.ranges else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", Handler
    httpd.shutdown()
    httpd.server_close()


def test_fetches_only_oxts_and_little_else(server, tmp_path, capsys):
    out = tmp_path / "out"
    fk.fetch_drive(DRIVE, out, server[0], 500.0, False)
    files = sorted(p.relative_to(out / ROOT / "oxts").as_posix() for p in out.rglob("*") if p.is_file())
    assert files == [f"data/{i:010d}.txt" for i in range(N)] + ["dataformat.txt", "timestamps.txt"]
    assert (out / ROOT / "oxts/data/0000000007.txt").read_text() == "7 " * 30
    assert [p.name for p in (out / ROOT).iterdir()] == ["oxts"]  # no temporary folder left
    assert int(re.search(r"done, (\d+) MB", capsys.readouterr().out)[1]) < 6  # the zip is 12 MB
    fk.fetch_drive(DRIVE, out, server[0], 500.0, False)
    assert "skipped" in capsys.readouterr().out


def test_list_and_size_limit_write_nothing(server, tmp_path):
    out = tmp_path / "out"
    fk.fetch_drive(DRIVE, out, server[0], 500.0, True)
    with pytest.raises(RuntimeError, match="max-mb"):
        fk.fetch_drive(DRIVE, out, server[0], 0.1, False)
    assert not out.exists()


def test_refuses_a_server_that_ignores_ranges(server, tmp_path):
    server[1].ranges = False
    with pytest.raises(RuntimeError, match="ignored the range"):
        fk.fetch_drive(DRIVE, tmp_path / "out", server[0], 500.0, False)
