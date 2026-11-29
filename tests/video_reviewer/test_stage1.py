import numpy as np

from video_reviewer import Config, analyze
from video_reviewer.media import frames, probe, rz, spike


def test_probe(synth):
    w, h, fps, dur = probe(synth)
    assert (w, h) == (180, 320) and abs(fps - 24) < 0.01 and abs(dur - 12) < 0.1


def test_robust_helpers():
    x = np.zeros(100)
    x[50] = 10
    assert rz(x)[50] > 6 and abs(rz(x)[10]) < 1
    assert spike(x)[50] > 6


def test_cuts_and_shots(synth):
    s1 = analyze(synth, Config(mask="none"))
    ts = [c["t"] for c in s1.cuts]
    assert len(ts) == 2, ts
    assert abs(ts[0] - 4.0) < 0.25 and abs(ts[1] - 8.0) < 0.25
    assert [s["shot"] for s in s1.shots] == [1, 2, 3]
    assert all(c["type"] == "scene-change" for c in s1.cuts)


def test_freeze_found_inside_a_shot(synth):
    s1 = analyze(synth, Config(mask="none"))
    assert len(s1.freezes) == 1
    a, b = s1.freezes[0]
    assert 5.3 < a < 5.9 and 6.7 < b < 7.2


def test_cover_all_windows_span_the_video_and_stay_short(synth):
    s1 = analyze(synth, Config(mask="none", cover="all"))
    assert s1.windows[0]["start"] == 0.0 and abs(s1.windows[-1]["end"] - s1.duration) < 0.1
    assert all(w["end"] - w["start"] <= 5.0 + 1e-6 for w in s1.windows)
    assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(s1.windows, s1.windows[1:]))


def test_flagged_mode_respects_budget(synth):
    s1 = analyze(synth, Config(mask="none", cover="flagged", budget=0.3))
    assert s1.seconds_watched <= 0.3 * s1.duration + 1e-6


def test_runs_without_gpu_or_server(synth):
    cfg = Config(mask="none")
    assert cfg.url is None or isinstance(cfg.url, str)   # nothing in stage 1 needs a server
    s1 = analyze(synth, cfg)
    assert s1.cpu_s < 60 and s1.n_frames > 100


def test_too_short_video_is_an_error(tmp_path):
    import subprocess
    p = tmp_path / "tiny.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=0.3:r=24", "-pix_fmt", "yuv420p", str(p)], check=True)
    import pytest
    with pytest.raises(ValueError):
        analyze(p, Config(mask="none"))


def test_frames_shape(synth):
    f = frames(synth, 4, 90, 160, ss=1.0, t=2.0)
    assert f.shape == (8, 160, 90, 3)
