import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("cv2")
import viewer.__main__ as site
from viewer import prepare
from viewer.prepare import short_name


@pytest.fixture
def get(tmp_path, monkeypatch):
    for ext, data in (("mp4", bytes(range(200))), ("pkl", b""), ("json", json.dumps({"name": "a"}).encode())):
        (tmp_path / f"a.{ext}").write_bytes(data)
    (tmp_path / "Big model").mkdir()
    (tmp_path / "Big model" / "a.pkl").write_bytes(b"")
    monkeypatch.setattr(prepare, "DATA", tmp_path)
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
    assert json.loads(get("/api/clips")[1]) == [{"name": "a", "models": ["YOLOv9-s", "Big model"]}]
    assert get("/api/clips", Host="evil.example")[0] == 403
    assert get("/video/b")[0] == get("/video/../a.json")[0] == 404
    assert get("/video/a", Range="bytes=10-19") == (206, bytes(range(10, 20)))
    assert get("/video/a", Range="bytes=-5") == (206, bytes(range(195, 200)))
    assert get("/video/a", Range="bytes=500-")[0] == 416


def test_runs_the_chosen_model_and_refuses_unknown_ones(get, monkeypatch):
    ran = []
    monkeypatch.setattr(site.subprocess, "run", lambda cmd, **k: ran.append(cmd[-2:]) or
                        site.subprocess.CompletedProcess(cmd, 0, b"{}", b""))
    assert get("/api/tracks/a")[0] == get("/api/tracks/a?model=Big%20model")[0] == 200
    assert ran == [["a", "YOLOv9-s"], ["a", "Big model"]]
    assert get("/api/tracks/a?model=../a")[0] == get("/api/tracks/a?model=None")[0] == 404


def test_short_names_match_the_label_files():
    names = {"10.0.0.1_Yard_10.0.0.1_20261121234816.mp4": "20261121234816",
             "10.0.0.1_Front_Road.mp4": "Front_Road", "622-front_road.mp4": "622-front_road"}
    assert {k: short_name(Path(k)) for k in names} == names
