"""Vertical Shorts: spec checks, prompt builder, slots and cuts on CPU; the ffmpeg join and voice timing on tiny synthetic media."""
import http.server
import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from onegpu_longvideo import recipe as R
from onegpu_longvideo import shorts as SH
from onegpu_longvideo import workflow as W
from onegpu_longvideo.comfy import ComfyClient, multipart

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "configs" / "shorts" / "examples"
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg not installed")


def _spec(tmp_path, **kw):
    sp = {"slug": "t", "prompt_mode": "cel", "hero": "a baker in a blue apron", "anchor": "hero.png",
          "scenes": [{"seconds": 10, "still": "s1.png", "narration": "One. Two.", "prompt": "0-5 s: she kneads. 5-10 s: she laughs."},
                     {"seconds": 12, "still": "s2.png", "narration": ["Three."], "prompt": "0-6 s: bread rises. 6-12 s: steam drifts."}]}
    sp.update(kw)
    p = tmp_path / "spec.yaml"
    import yaml
    p.write_text(yaml.safe_dump(sp))
    return SH.load_spec(p)


def test_examples_check_clean():
    for name in ("dancing-plague", "noon-shadow-earth", "molasses-wave"):
        spec = SH.load_spec(EX / f"{name}.yaml")
        assert SH.blocking(SH.check_spec(spec)) == [], name


def test_cel_prompt_refs_camera_and_tail(tmp_path):
    spec = _spec(tmp_path)
    p0, p1 = SH.build_prompt(spec, 0), SH.build_prompt(spec, 1)
    assert p0.startswith("<Picture 1> is the first frame") and "<Picture 2> is the main character (a baker in a blue apron)" in p0
    assert SH.CAMERA_ROTATION[0] in p0 and SH.CAMERA_ROTATION[1] in p1
    assert p0.endswith(SH.TAIL) and len(p0.split()) <= 600
    assert [p.name for p in SH.scene_images(spec, 0)] == ["s1.png", "hero.png"]


def test_anchor_equal_to_still_is_sent_once(tmp_path):
    spec = _spec(tmp_path, anchor="s1.png")
    assert [p.name for p in SH.scene_images(spec, 0)] == ["s1.png"]
    assert "<Picture 2>" not in SH.build_prompt(spec, 0)


def test_narration_string_is_split(tmp_path):
    assert _spec(tmp_path)["scenes"][0]["narration"] == ["One.", "Two."]


def test_check_catches_bad_scenes(tmp_path):
    spec = _spec(tmp_path)
    spec["scenes"][1].update(seconds=20, camera=SH.CAMERA_ROTATION[0])
    spec["scenes"][0]["narration"] = []
    got = " | ".join(SH.check_spec(spec))
    assert "scene 2: 20.0 s is outside" in got and "scene 1: no narration" in got and "same camera move" in got


def test_long_narration_is_a_warning_only(tmp_path):
    spec = _spec(tmp_path)
    spec["scenes"][0]["narration"] = ["word " * 60]
    probs = SH.check_spec(spec)
    assert any(p.startswith("warning:") for p in probs) and SH.blocking(probs) == []


def test_scene_recipe_and_graph(tmp_path):
    spec = _spec(tmp_path)
    base = R.load(ROOT / "configs" / "shorts" / "cel_vertical.yaml")
    rc = SH.scene_recipe(base, spec, 1, ["t_s2.png", "t_hero.png"])
    assert (rc.name, rc.width, rc.height, rc.seconds) == ("t_scene02", 576, 1024, 12.0)
    assert rc.frames != base.frames and rc.frames >= 12 * 24
    g = W.build(SH.build_prompt(spec, 1), rc)
    assert W.validate(g) == [] and g["img1"]["inputs"]["image"] == "t_hero.png" and g["guider"]["class_type"] == "BasicGuider"


def test_slots_and_cut_plan(tmp_path):
    spec = _spec(tmp_path)
    timing = SH.voice_timing([1.0, 2.0, 1.5], gap=0.1)
    assert timing["t0"] == [0.0, 1.1, 3.2] and timing["total"] == pytest.approx(4.8)
    assert SH.scene_slots(spec, timing) == [(0.0, 3.2), (3.2, 4.8)]
    with pytest.raises(ValueError):
        SH.scene_slots(spec, SH.voice_timing([1.0], 0.1))
    plan = SH.cut_plan(10.0)
    assert [p[2] for p in plan] == [False, True, False] and sum(p[1] for p in plan) == pytest.approx(10.0)
    assert SH.punch_crop(1080, 1920) == "crop=830:1476:125:120,scale=1080:1920:flags=lanczos"


def test_multipart_and_upload(tmp_path):
    body, ctype = multipart({"overwrite": "true"}, "image", "a.png", b"\x89PNG")
    assert ctype.startswith("multipart/form-data; boundary=") and b'filename="a.png"' in body and b"\x89PNG" in body
    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"], seen["len"] = self.path, int(self.headers["Content-Length"])
            self.rfile.read(seen["len"])
            out = json.dumps({"name": "t_a.png", "subfolder": "", "type": "input"}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    img = tmp_path / "a.png"
    img.write_bytes(b"\x89PNG")
    assert ComfyClient(f"http://127.0.0.1:{srv.server_port}").upload(img, name="t_a.png") == "t_a.png"
    assert seen["path"] == "/upload/image" and seen["len"] > 0
    srv.server_close()


def _ff(*a):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *a], check=True)


@needs_ffmpeg
def test_voice_and_join_end_to_end(tmp_path):
    spec = _spec(tmp_path)
    wavs = []
    for k, d in enumerate([1.0, 1.2, 0.8]):
        w = tmp_path / f"s{k + 1:02d}.wav"
        _ff("-f", "lavfi", "-i", f"sine=frequency={300 + 100 * k}:duration={d}", "-ar", "24000", str(w))
        wavs.append(w)
    t = SH.build_voice(wavs, tmp_path / "voice", gap=0.12)
    assert len(t["t0"]) == 3 and t["total"] == pytest.approx(3.36, abs=0.05)
    clips = tmp_path / "clips"
    clips.mkdir()
    _ff("-f", "lavfi", "-i", "testsrc=size=72x128:rate=24:duration=2.4", "-f", "lavfi", "-i", "sine=frequency=880:duration=2.4", "-shortest",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clips / "scene01.mp4"))
    _ff("-f", "lavfi", "-i", "testsrc=size=72x128:rate=24:duration=0.6", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clips / "scene02.mp4"))  # no audio
    res = SH.join_short(spec, clips, tmp_path / "voice", tmp_path / "final.mp4", size=(108, 192), piece_s=1.0)
    assert Path(res["out"]).exists() and res["pieces"] == 3
    assert res["seconds"] == pytest.approx(t["total"], abs=0.25)
    assert 2 in res["held_last_frame_s"]  # 0.6 s clip, ~1.0 s slot: last frame held and reported
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(tmp_path / "final.mp4")]
    v = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    assert v == "108,192"


@needs_ffmpeg
def test_motion_static_vs_moving(tmp_path):
    pytest.importorskip("cv2")
    still, moving = tmp_path / "still.mp4", tmp_path / "moving.mp4"
    _ff("-f", "lavfi", "-i", "color=c=gray:size=144x256:rate=8:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(still))
    _ff("-f", "lavfi", "-i", "mandelbrot=size=144x256:rate=8", "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(moving))
    m = SH.motion(moving)
    assert m["frames"] >= 15 and m["meanabs"] is not None and m["meanabs"] > 0
    assert SH.motion(still)["meanabs"] in (None, 0.0)
