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
    assert get("/api/run/a?model=Big%20model&again=1", "POST", Origin="self")[0] == 202
    assert started[1:] == [("a", "Big model", None)]


def test_model_details_come_from_the_file_and_a_broken_file_is_reported(get, tmp_path, monkeypatch):
    from viewer import about
    monkeypatch.setattr(prepare, "MODELS", tmp_path)
    (tmp_path / "Big 1.onnx").write_bytes(b"x" * 2_000_000)
    assert get("/api/model/Big%201")[0] == 500 and get("/api/model/Other")[0] == 404
    meta = {"model_family": "yolox", "size": "l", "names": '{"0": "person", "1": "dog", "2": "car"}'}
    session = type("S", (), {
        "get_inputs": lambda s: [type("I", (), {"shape": ["batch", 3, 416, 640], "type": "tensor(float)"})],
        "get_modelmeta": lambda s: type("M", (), {"custom_metadata_map": meta})})
    monkeypatch.setattr(about.ort, "InferenceSession", lambda *a, **k: session())
    got = json.loads(get("/api/model/Big%201")[1])
    assert got["Input size"] == "640 × 416" and got["Type"] == "YOLOX L" and got["We use"] == "person, car"
    assert got["File"] == "Big 1.onnx" and got["File size"] == "2 MB"


def test_model_views_are_shown_and_old_recordings_still_open(tmp_path, monkeypatch):
    import pickle
    from adapters.detections import Detections
    from tracker import SceneState
    from viewer import tracks
    for module in (prepare, tracks):
        monkeypatch.setattr(module, "DATA", tmp_path)
    (tmp_path / "a.json").write_text(json.dumps({"name": "a", "camera": None}))
    frames = [(k, k / 5, Detections.empty(), SceneState()) for k in range(2)]
    rec = {"size": (1280, 720), "frames": frames}
    (tmp_path / "a.pkl").write_bytes(pickle.dumps(rec))
    old = tracks.build("a")
    assert old["squares"] == [[0, 0, .5625, 1], [.4375, 0, 1, 1]] and not old["closeups"] and old["run"] is None
    run = {"on": "GPU", "ms": 200, "day": "2026-01-01"}
    (tmp_path / "a.pkl").write_bytes(pickle.dumps(rec | {"closeups": [None, (640, 0, 360)], "run": run}))
    new = tracks.build("a")
    assert new["run"] == run and "closeup" not in new["seen"][0]
    assert new["seen"][1]["closeup"] == [.5, 0, .7812, .5]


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


def test_a_model_run_again_replaces_its_result_only_when_complete(tmp_path, monkeypatch):
    from viewer import jobs
    for ext, data in (("pkl", b"old"), ("mp4", b"video"), ("json", b'{"name": "a", "exact": true}')):
        (tmp_path / f"a.{ext}").write_bytes(data)
    (tmp_path / "clip").mkdir()
    clip = tmp_path / "clip" / "a.avi"
    clip.touch()
    monkeypatch.setattr(prepare, "DATA", tmp_path)
    monkeypatch.setattr(jobs, "source_of", lambda clip: clip)
    monkeypatch.setattr(jobs, "files", lambda: {prepare.DEFAULT: "m", "New": "m"})
    commands = []
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda cmd, **k: commands.append(cmd) or type(
        "P", (), {"stdout": [], "wait": lambda s, *a: 0})())
    for model in (prepare.DEFAULT, "New"):
        assert jobs.Job().start("a", model, None) is None
    assert ["--again" in c for c in commands] == [True, False]

    monkeypatch.setattr("sys.argv", ["prepare", str(clip), "--again"])

    def fails(*a):
        raise SystemExit("recording failed")
    monkeypatch.setattr(prepare, "record", fails)
    with pytest.raises(SystemExit):
        prepare.main()
    assert (tmp_path / "a.pkl").read_bytes() == b"old"
    monkeypatch.setattr(prepare, "record", lambda clip, out, *a: out.write_bytes(b"new"))
    assert prepare.main() == 0
    assert (tmp_path / "a.pkl").read_bytes() == b"new" and (tmp_path / "a.mp4").read_bytes() == b"video"


def test_the_site_shows_the_very_pictures_the_model_got(tmp_path):
    import cv2
    import numpy as np

    def pictures(file):
        v = cv2.VideoCapture(str(file))
        while (got := v.read())[0]:
            yield got[1]
    for name, codec, exact in (("a.mkv", ["libx264", "-bf", "0"], True), ("b.avi", ["mjpeg"], False)):
        clip, out = tmp_path / name, tmp_path / f"{name}.mp4"
        prepare.subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=10:d=2",
                                "-pix_fmt", "yuvj420p", "-c:v", *codec, str(clip)], check=True)
        info = prepare.copy_video(clip, out)
        assert info == {"fps": 10, "frames": 20, "size": [320, 180], "exact": exact}
        before, after = list(pictures(clip)), list(pictures(out))
        assert len(after) == 20 and after[0].shape == before[0].shape
        apart = max(np.abs(a.astype(int) - b).mean() for a, b in zip(before, after))
        assert apart == 0 if exact else apart < 6


def test_prepare_takes_folders_and_one_bad_video_does_not_stop_the_rest(tmp_path, monkeypatch, capsys):
    folder, data = tmp_path / "in", tmp_path / "data"
    folder.mkdir()
    for name in ("b.mp4", "a.MKV", "bad.mp4", "a_tracks.mp4", "notes.txt", "b.mp4:Zone.Identifier", ".x.mp4"):
        (folder / name).write_bytes(b"1")
    (folder / "deeper").mkdir()
    (tmp_path / "empty").mkdir()
    other = tmp_path / "b.mp4"                       # another video that would get the same name
    other.write_bytes(b"22")
    monkeypatch.setattr(prepare, "DATA", data)
    import pickle

    def record(clip, out, *a):
        if clip.name == "bad.mp4":
            raise prepare.Failed("bad.mp4: recording failed")
        out.write_bytes(pickle.dumps({"frames": [(0, 1.5, None, None)]}))
    monkeypatch.setattr(prepare, "record", record)
    monkeypatch.setattr(prepare, "copy_video", lambda clip, out: out.write_bytes(b"") and {} or {"exact": True})

    def run(*given):
        monkeypatch.setattr("sys.argv", ["prepare", *map(str, given)])
        return prepare.main()
    assert run(folder, folder / "b.mp4", other) == 1
    assert sorted(f.name for f in data.iterdir()) == [f"{n}.{e}" for n in "ab" for e in ("json", "mp4", "pkl")]
    said = capsys.readouterr().out
    assert "[1 of 4] a.MKV" in said and "2 of 4 ready. Failed: bad.mp4, b.mp4" in said and "Rename one" in said
    assert json.loads((data / "b.json").read_text())["source"] == str((folder / "b.mp4").resolve())
    assert run(folder / "b.mp4") == 0
    for wrong in (folder / "bad.mp4", tmp_path / "empty", tmp_path / "missing"):
        with pytest.raises(SystemExit):
            run(wrong)


def test_short_names_match_the_label_files():
    names = {"10.0.0.1_Yard_10.0.0.1_20261121234816.mp4": "20261121234816",
             "10.0.0.1_Front_Road.mp4": "Front_Road", "622-front_road.mp4": "622-front_road"}
    assert {k: short_name(Path(k)) for k in names} == names
