import http.client
import json
import threading
import time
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

    def ask(path, method="GET", **headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        if headers.get("Origin") == "self":
            headers["Origin"] = f"http://127.0.0.1:{server.server_port}"
        c.request(method, path, headers=headers)
        r = c.getresponse()
        return r.status, r.read()
    yield ask
    server.shutdown()


def test_serves_only_known_clips_to_this_computer(get):
    assert json.loads(get("/api/clips")[1])["clips"] == [{"name": "a", "models": ["YOLOv9-s", "Big model"]}]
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


def test_only_the_site_itself_can_start_a_known_model_on_a_known_clip(get, tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(site.JOB, "start", lambda *a: started.append(a))
    monkeypatch.setattr(prepare, "MODELS", tmp_path)
    for name in ("New.onnx", "Big model.onnx", "notes.txt", "-odd.onnx"):
        (tmp_path / name).touch()
    can_run = json.loads(get("/api/clips")[1])["can_run"]         # new files without a restart
    assert [m for m in can_run if m != prepare.DEFAULT] == ["Big model", "New"]
    (tmp_path / "a.json").write_text(json.dumps({"name": "a", "camera": None, "source": "/secret/a.mp4"}))
    assert b"secret" not in get("/api/clips")[1]
    run = "/api/run/a?model=New"
    assert get(run, "POST")[0] == get(run, "POST", Origin="http://evil.example")[0] == 403
    assert get("/api/run/b?model=New", "POST", Origin="self")[0] == 404
    assert get("/api/run/a?model=Other", "POST", Origin="self")[0] == 404
    assert get("/api/run/a?model=Big%20model", "POST", Origin="self")[0] == 409     # done already
    assert not started
    assert get(run, "POST", Origin="self")[0] == 202 and started == [("a", "New", None)]


def test_a_job_reports_progress_failure_and_stop(tmp_path, monkeypatch):
    from viewer import jobs
    monkeypatch.setattr(jobs, "source_of", lambda clip: tmp_path)
    monkeypatch.setattr(jobs, "files", lambda: {"M": tmp_path})
    real = jobs.subprocess.Popen

    def script(code):
        monkeypatch.setattr(jobs.subprocess, "Popen", lambda cmd, **k: real([cmd[0], "-uc", code], **k))

    def wait(job, state):
        for _ in range(100):
            if job.state["state"] == state:
                return True
            time.sleep(.05)
    job = jobs.Job()
    script("print('progress 0.2 GPU'); print('progress 0.6 GPU')")
    assert job.start("a", "M", None) is None and wait(job, "ready")
    assert job.state["done"] == 0.6 and job.state["on"] == "GPU"
    script("raise SystemExit('no such thing')")
    assert job.start("a", "M", None) is None and wait(job, "failed") and "no such thing" in job.state["error"]
    script("import time; time.sleep(60)")
    assert job.start("a", "M", None) is None
    assert "still running" in job.start("b", "M", None)
    job.stop()
    assert job.state["state"] == "stopped" and job.process.poll() is not None


def test_short_names_match_the_label_files():
    names = {"10.0.0.1_Yard_10.0.0.1_20261121234816.mp4": "20261121234816",
             "10.0.0.1_Front_Road.mp4": "Front_Road", "622-front_road.mp4": "622-front_road"}
    assert {k: short_name(Path(k)) for k in names} == names
