import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("cv2")
import viewer.__main__ as site
from viewer.prepare import short_name


@pytest.fixture
def get(tmp_path, monkeypatch):
    for ext, data in (("mp4", bytes(range(200))), ("pkl", b""), ("json", json.dumps({"name": "a"}).encode())):
        (tmp_path / f"a.{ext}").write_bytes(data)
    monkeypatch.setattr(site, "DATA", tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), site.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, **headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        c.request("GET", path, headers=headers)
        r = c.getresponse()
        return r.status, r.read()
    yield ask
    server.shutdown()


def test_serves_only_known_clips_to_this_computer(get):
    assert get("/api/clips") == (200, b'[{"name": "a"}]')
    assert get("/api/clips", Host="evil.example")[0] == 403
    assert get("/video/b")[0] == get("/video/../a.json")[0] == 404
    assert get("/video/a", Range="bytes=10-19") == (206, bytes(range(10, 20)))
    assert get("/video/a", Range="bytes=-5") == (206, bytes(range(195, 200)))
    assert get("/video/a", Range="bytes=500-")[0] == 416


def test_short_names_match_the_label_files():
    names = {"10.0.0.1_Yard_10.0.0.1_20261121234816.mp4": "20261121234816",
             "10.0.0.1_Front_Road.mp4": "Front_Road", "622-front_road.mp4": "622-front_road"}
    assert {k: short_name(Path(k)) for k in names} == names
