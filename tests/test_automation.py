import json
import shutil
import subprocess

import numpy as np
import pytest

from onegpu_longvideo import cli, flow, runfolder, takes, voice
from onegpu_longvideo.qa import stage1


def test_stage1_clean_and_flags():
    n = 240
    feats = {"fps": 24, "frame_diff": [1.0 + 0.01 * (i % 3) for i in range(n)], "luma": [100.0] * n}
    assert stage1.run(feats)["stage1_pass"]
    feats["frame_diff"][120] = 60.0
    feats["luma"] = [100.0] * 120 + [140.0] * 120
    feats["cos_to_ref"] = [0.7] * 60 + [0.2] * 30 + [0.7] * 150
    r = stage1.run(feats)
    kinds = {f["kind"] for f in r["flags"]}
    assert {"seam", "light_step", "identity"} <= kinds and not r["stage1_pass"] and r["windows"]
    assert "pose_desc" in " ".join(r["skipped"])


def test_extract_cheap_and_embedder(tmp_path):
    cv2 = pytest.importorskip("cv2")
    p = str(tmp_path / "t.avi")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 24, (64, 48))
    for i in range(48):
        w.write(np.full((48, 64, 3), 50 if i < 24 else 200, np.uint8))
    w.release()
    f = stage1.extract_cheap(p)
    assert len(f["luma"]) == 48 and max(f["frame_diff"]) > 100
    cos = stage1.extract_with_embedder(p, lambda fr: [1.0, 0.0], [1.0, 0.0])
    assert len(cos) == 48 and min(cos) > 0.99
    assert stage1.run_video(p)["flags"]


def test_pick_take(tmp_path):
    def w(name, win, inv=0):
        (tmp_path / name).write_text(json.dumps({"win_wer": win, "windows": [{"invented": inv}], "last_word_s": 28}))
        return str(tmp_path / name)
    a, b, c = w("a.json", [0, 0.07, 0], 2), w("b.json", [0, 0, 0]), w("c.json", [0, 0, 0.02])
    r = takes.pick([a, c, b])
    assert r["best"] == 2 and r["ok"]
    assert not takes.pick([a, c])["ok"]


def test_voice_post(tmp_path):
    sf = pytest.importorskip("soundfile")
    sr = 16000
    x = (np.random.default_rng(0).standard_normal(sr * 10) * 0.1).astype("float32")
    sf.write(tmp_path / "o.wav", x, sr)
    sf.write(tmp_path / "c.wav", x[: sr * 10 - 123], sr)
    r = voice.post(str(tmp_path / "o.wav"), str(tmp_path / "c.wav"), str(tmp_path / "out.wav"), [0, 0], [0, 0])
    assert r["len_diff"] == 0 and r["wer_guard"] and r["lag_ok"] and r["listening_approved"] is False
    assert not voice.post(str(tmp_path / "o.wav"), str(tmp_path / "c.wav"), str(tmp_path / "out.wav"), [0, 0], [0, 0.05])["wer_guard"]


def test_flow_init_keeps_human_gates_false(tmp_path):
    (tmp_path / "timings.jsonl").write_text('{"stage":"render","seconds":600,"ok":true}\n{"stage":"upscale","seconds":20,"ok":true}\n')
    (tmp_path / "stage1.json").write_text(json.dumps({"stage1_pass": True}))
    (tmp_path / "voice.json").write_text(json.dumps({"len_diff": 0, "wer_guard": True}))
    runfolder.write(tmp_path)
    m = json.loads((tmp_path / "flow_run.json").read_text())
    assert m["render_s"] == 600 and m["upscale_s"] == 20 and m["qa"]["stage1_pass"] is True
    assert m["qa"]["contact_sheet_reviewed"] is False and m["voice"]["listening_approved"] is False
    with pytest.raises(FileExistsError):
        runfolder.write(tmp_path)
    rows = flow.check(tmp_path)
    assert not flow.passed(rows)   # human gates open
    assert any(r["gate"] == "contact sheet reviewed by a person" and not r["pass"] for r in rows)


@pytest.mark.skipif(not shutil.which("ffprobe") or not shutil.which("ffmpeg"), reason="ffmpeg needed")
def test_probe(tmp_path):
    p = tmp_path / "t.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=24:d=1", "-f", "lavfi", "-i", "sine=d=1",
                    "-c:v", "libx264", "-c:a", "aac", "-b:a", "192k", "-shortest", str(p)], check=True)
    r = runfolder.probe(p)
    assert (r["width"], r["height"], r["vcodec"], r["acodec"]) == (320, 240, "h264", "aac")


def test_cli_registered():
    for c in ("stage1", "pick-take", "voice", "flow-init"):
        with pytest.raises(SystemExit) as e:
            cli.main([c, "--help"])
        assert e.value.code == 0
