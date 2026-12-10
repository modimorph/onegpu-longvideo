"""Film join (plain concat, crf 17), restart-safe attempts, several films per olv film call, and the measured size in clip captions."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from onegpu_longvideo import cli, clipdir, film, gpulock
from onegpu_longvideo import recipe as R

ROOT = Path(__file__).resolve().parents[1]
PF = ROOT / "configs" / "production-fast.yaml"
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg and ffprobe")


def tiny_clip(path: Path, seconds: float = 1.0, size: str = "64x36", colour: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={colour}:s={size}:d={seconds}:r=24", "-f", "lavfi",
                    "-i", f"sine=frequency=440:duration={seconds}", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(path)], check=True)
    return path


def rendered_film(root: Path, n: int = 3, exec_s=(80.0, 90.5, 100.25)) -> Path:
    film_dir = root / "it's a film"
    for i in range(1, n + 1):
        tiny_clip(film_dir / f"clip{i}" / "video.mp4", colour=("red", "green", "blue")[(i - 1) % 3])
        (film_dir / f"clip{i}" / "prompt.md").write_text("x")
        if exec_s:
            (film_dir / f"clip{i}" / "render.json").write_text(json.dumps({"exec_s": exec_s[i - 1]}))
    return film_dir


@needs_ffmpeg
def test_join_film_plain_concat(tmp_path):
    film_dir = rendered_film(tmp_path)
    res = film.join_film(film_dir, log=lambda m: None)
    out = film_dir / "final" / "it's a film.mp4"
    assert res["file"] == str(out) and out.exists() and res["clips"] == [1, 2, 3]
    assert (res["width"], res["height"]) == (64, 36) and abs(res["seconds"] - 3.0) < 0.2
    assert res["render_s"] == 270.8
    assert res["caption"].startswith("it's a film: ") and "from 3 clips, generated in 270.8 s (64x36, plain concat, crf 17)" in res["caption"]
    assert json.loads((out.parent / "it's a film.json").read_text())["caption"] == res["caption"]
    assert sorted(p.name for p in out.parent.iterdir()) == ["it's a film.json", "it's a film.mp4"]
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(out)],
                             capture_output=True, text=True, check=True).stdout.split()
    assert streams == ["h264", "aac"]


@needs_ffmpeg
def test_join_film_without_records_says_so(tmp_path):
    film_dir = rendered_film(tmp_path, n=2, exec_s=None)
    res = film.join_film(film_dir, tmp_path / "out.mp4", tag="demo", log=lambda m: None)
    assert res["render_s"] is None and "generation time not recorded for every clip" in res["caption"]


def test_join_film_needs_every_clip(tmp_path):
    film_dir = tmp_path / "demo"
    for i in (1, 2):
        (film_dir / f"clip{i}").mkdir(parents=True)
        (film_dir / f"clip{i}" / "prompt.md").write_text("x")
    (film_dir / "clip1" / "video.mp4").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="clip2"):
        film.join_film(film_dir)
    with pytest.raises(FileNotFoundError, match="no clipN"):
        film.join_film(tmp_path / "demo" / "clip1")


def test_with_attempts():
    calls, waits, logs = [], [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("ComfyUI went away")
        return "ok"

    assert film.with_attempts(flaky, 4, 5.0, what="film demo", log=logs.append, sleep=waits.append) == "ok"
    assert len(calls) == 3 and waits == [5.0, 5.0] and logs[0] == "film demo: failed (attempt 1 of 4): ComfyUI went away"
    def broken():
        raise RuntimeError("still down")

    with pytest.raises(RuntimeError, match="still down"):
        film.with_attempts(broken, 2, 0, log=lambda m: None, sleep=lambda s: None)


@needs_ffmpeg
def test_render_chain_caption_uses_the_file_size(tmp_path):
    from test_production_fast import FakeClient, make_film

    clips = clipdir.load_film(make_film(tmp_path, 1))

    class Vertical(FakeClient):
        def result(self, pid, g, dest, timeout_s=0):
            tiny_clip(Path(dest), size="36x64")
            return {"prompt_id": pid, "exec_s": 88.3, "save_s": 5.5, "remote_file": "x.mp4"}

    captions, logs = [], []
    film.render_chain(Vertical(), clips, R.load(PF), tag="demo", on_clip=lambda p, c: captions.append(c), settle_s=0, log=logs.append)
    assert captions == ["demo clip 1: 10.12 s video, generated in 88.3 s (36x64, 243 frames, production-fast)"]
    rec = json.loads(clips[0].record.read_text())
    assert (rec["width"], rec["height"], rec["file_width"], rec["file_height"]) == (1024, 576, 36, 64)
    assert "clip1: file is 36x64, recipe asked 1024x576" in logs


@needs_ffmpeg
def test_cli_films_attempts_join_and_final_hook(tmp_path, monkeypatch):
    from test_production_fast import make_film

    films = []
    for name in ("one", "two"):
        d = make_film(tmp_path / name, 2)
        films.append(d.rename(tmp_path / name / f"film-{name}"))
    tries = {"film-one": 0, "film-two": 0}

    def fake_chain(cli_, clips, base, *, tag, **kw):
        tries[tag] += 1
        if tag == "film-one" and tries[tag] == 1:
            raise RuntimeError("connection refused")
        for c in clips:
            tiny_clip(c.video)
            c.record.write_text(json.dumps({"exec_s": 10.0}))
        return {"clips": [c.index for c in clips]}

    monkeypatch.setattr(film, "render_chain", fake_chain)
    monkeypatch.setattr(gpulock, "require_idle_queue", lambda c: None)
    hook_log = tmp_path / "hook.txt"
    hook = f"python3 -c \"import sys; open(sys.argv[1], 'a').write(sys.argv[2] + chr(10))\" {hook_log} {{caption}}"
    cli.main(["film", *map(str, films), "--attempts", "2", "--retry-wait", "0", "--join", "--on-final", hook,
              "--lock", str(tmp_path / "gpu.lock"), "--server", "http://127.0.0.1:1"])
    assert tries == {"film-one": 2, "film-two": 1}
    lines = hook_log.read_text().splitlines()
    assert [ln.split(":")[0] for ln in lines] == ["film-one", "film-two"] and "from 2 clips, generated in 20.0 s (64x36" in lines[0]
    assert (films[1] / "final" / "film-two.mp4").exists()


def test_cli_film_reports_unfinished_films(tmp_path, monkeypatch):
    from test_production_fast import make_film

    d = make_film(tmp_path, 1)
    def down(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(film, "render_chain", down)
    monkeypatch.setattr(gpulock, "require_idle_queue", lambda c: None)
    with pytest.raises(SystemExit, match="films not finished: demo"):
        cli.main(["film", str(d), "--retry-wait", "0", "--lock", str(tmp_path / "gpu.lock"), "--server", "http://127.0.0.1:1"])
    with pytest.raises(SystemExit, match="--tag works with one film folder only"):
        cli.main(["film", str(d), str(d), "--tag", "x"])


@needs_ffmpeg
def test_shorts_size_label_reads_the_file(tmp_path):
    from onegpu_longvideo import shorts

    rc = R.load(PF)
    assert shorts.file_size_label(tiny_clip(tmp_path / "v.mp4", size="36x64"), rc) == "36x64"
    (tmp_path / "broken.mp4").write_bytes(b"x")
    assert shorts.file_size_label(tmp_path / "broken.mp4", rc) == "1024x576"
