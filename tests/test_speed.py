"""Opt-in speed settings from docs/SPEED.md: async save, encode-only graphs, multi-clip render with pre-encode, the AudioV2 speech gate."""
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from onegpu_longvideo import cli as CLI
from onegpu_longvideo import film
from onegpu_longvideo import recipe as R
from onegpu_longvideo import workflow as W
from onegpu_longvideo.comfy import ComfyClient
from onegpu_longvideo.qa import audio_gate as AG

ROOT = Path(__file__).resolve().parents[1]
MSG = [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 89250}]]


def fast_recipe(**kw):
    return R.Recipe(**{"steps": 6, "save_async": True, "upscale_in_graph": False, "image_refs": ["a.png", "b.png"], **kw})


def test_save_async_needs_upscale_off():
    with pytest.raises(ValueError, match="upscale_in_graph"):
        R.Recipe(save_async=True)


def test_save_async_graph():
    g = W.build("x", fast_recipe())
    assert g["save"]["class_type"] == "OLVSaveVideoAsync" and g["save"]["inputs"]["video"] == ["video", 0]
    assert g["sigmas"]["inputs"]["steps"] == 6 and W.validate(g) == [] and W.uses_custom_nodes(g)


def test_default_graph_unchanged():
    g = W.build("x", R.Recipe(upscale_in_graph=False))
    assert g["save"]["class_type"] == "SaveVideo" and g["sigmas"]["inputs"]["steps"] == 8


def test_encode_graph_matches_render_nodes():
    g = W.build("x", fast_recipe(voice_ref="v.wav"))
    e = W.encode_graph(g)
    assert set(e) == {"clip", "vvae", "avae", "cond", "img0", "img1", "aud0", "encout"}
    assert all(e[k] == g[k] for k in e if k != "encout")
    assert e["encout"] == {"class_type": "PreviewAny", "inputs": {"source": ["cond", 0]}}
    assert W.validate(e) == []
    e["cond"]["inputs"]["prompt"] = "changed"
    assert g["cond"]["inputs"]["prompt"] != "changed"


class FakeComfy:
    def __init__(self, fail_on=()):
        self.calls, self.fail_on, self.n = [], set(fail_on), 0

    def free(self):
        self.calls.append("free")

    def unload(self):
        self.calls.append("unload")

    def queue(self, g):
        self.n += 1
        kind = "enc" if "encout" in g else "render"
        self.calls.append(f"queue_{kind}")
        return f"{kind}{self.n}"

    def wait(self, pid, timeout_s):
        self.calls.append(f"wait_{pid}")
        return {"status": {"completed": True, "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 9000}]]}}

    def result(self, pid, graph, dest, timeout_s, raw_dest):
        self.calls.append(f"result_{pid}")
        if pid in self.fail_on:
            raise RuntimeError("boom")
        return {"prompt_id": pid, "file": str(dest), "exec_s": 88.3}


def jobs(tmp_path, n=3):
    return [film.Job(f"c{i}", W.build(f"prompt {i}", fast_recipe(name=f"c{i}")), tmp_path / f"c{i}.mp4") for i in range(n)]


def test_render_all_order_free_once_encodes_then_renders(tmp_path):
    c = FakeComfy()
    res = film.render_all(c, jobs(tmp_path), encode_first=True, free_first=True, settle_s=0)
    assert c.calls[0] == "free" and c.calls.count("free") == 1
    assert c.calls[1:10] == ["unload", "queue_enc", "wait_enc1", "unload", "queue_enc", "wait_enc2", "unload", "queue_enc", "wait_enc3"]
    assert c.calls[10:13] == ["queue_render"] * 3
    assert c.calls[13:] == ["result_render4", "result_render5", "result_render6"]
    assert res["ok"] == 3 and res["failed"] == 0 and [x["encode_s"] for x in res["clips"]] == [8.0] * 3


def test_render_all_no_free_between_renders_and_keeps_going(tmp_path):
    c = FakeComfy(fail_on={"render2"})
    res = film.render_all(c, jobs(tmp_path), settle_s=0)
    assert "free" not in c.calls and "unload" not in c.calls
    assert res["failed"] == 1 and res["clips"][1]["error"] == "boom" and res["clips"][2]["exec_s"] == 88.3


def client(monkeypatch, h, done="5.21 1765.0"):
    c = ComfyClient("http://x")
    calls = []
    monkeypatch.setattr(c, "queue", lambda g: (calls.append("queue"), "pid")[1])
    monkeypatch.setattr(c, "wait", lambda pid, t: h)
    monkeypatch.setattr(c, "download", lambda item, dest: (calls.append(("download", item["filename"], item["subfolder"])), Path(dest))[1])
    monkeypatch.setattr(c, "wait_async_save", lambda item: (calls.append(("done", item["filename"])), float(done.split()[0]))[1])
    return c, calls


def test_run_async_save_waits_for_done(tmp_path, monkeypatch):
    item = {"filename": "c0_00001_.mp4", "subfolder": "onegpu", "type": "output"}
    h = {"status": {"completed": True, "messages": MSG}, "outputs": {"save": {"olv_async_video": [item]}}}
    c, calls = client(monkeypatch, h)
    res = c.run(W.build("x", fast_recipe()), tmp_path / "c0.mp4")
    assert calls == ["queue", ("done", "c0_00001_.mp4"), ("download", "c0_00001_.mp4", "onegpu")]
    assert res["exec_s"] == 88.2 and res["save_s"] == 5.21 and res["remote_file"] == "c0_00001_.mp4"


def test_run_async_without_output_fails(tmp_path, monkeypatch):
    c, calls = client(monkeypatch, {"status": {"completed": True, "messages": MSG}, "outputs": {}})
    with pytest.raises(RuntimeError, match="async save"):
        c.run(W.build("x", fast_recipe()), tmp_path / "c0.mp4")
    assert calls == ["queue"]


def test_run_async_rejects_raw_dest_before_queue(tmp_path, monkeypatch):
    c, calls = client(monkeypatch, {})
    with pytest.raises(RuntimeError, match="raw take"):
        c.run(W.build("x", fast_recipe()), tmp_path / "a.mp4", raw_dest=tmp_path / "r.mp4")
    assert calls == []


def test_wait_async_save_polls_until_done(monkeypatch):
    import io
    import urllib.error

    c = ComfyClient("http://x")
    seen = []

    def fake_open(url, timeout):
        seen.append(url)
        if len(seen) < 3:
            raise urllib.error.HTTPError(url, 404, "nf", {}, None)
        return io.BytesIO(b"6.012 1765.5")

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    assert c.wait_async_save({"filename": "a.mp4", "subfolder": "s"}, poll_s=0) == 6.012
    assert "filename=a.mp4.done" in seen[-1] and "subfolder=s" in seen[-1] and len(seen) == 3


def write_recipe(tmp_path, name):
    (tmp_path / f"{name}.txt").write_text("A quiet harbour at dawn, gulls, soft waves.")
    path = tmp_path / f"{name}.yaml"
    path.write_text(f"name: {name}\nprompt_file: {name}.txt\nseconds: 15.79\nwidth: 576\nheight: 1024\nsteps: 6\nrealism: 0\n"
                    "upscale_in_graph: false\nsave_async: true\n")
    return str(path)


def test_cli_render_film(tmp_path, monkeypatch, capsys):
    fake = FakeComfy()
    monkeypatch.setattr("onegpu_longvideo.comfy.ComfyClient", lambda server=None: fake)
    monkeypatch.setattr(film.time, "sleep", lambda s: None)
    a, b = write_recipe(tmp_path, "a"), write_recipe(tmp_path, "b")
    with pytest.raises(SystemExit) as e:
        CLI.main(["render", a, b, "--pre-encode", "--free-first", "--force", "--out-dir", str(tmp_path / "out")])
    assert e.value.code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] == 2 and [x["name"] for x in out["clips"]] == ["a", "b"]
    assert fake.calls.count("queue_enc") == 2 and fake.calls.count("free") == 1
    assert (tmp_path / "out" / "a_recipe.json").exists() and json.loads((tmp_path / "out" / "timings.jsonl").read_text())["stage"] == "render_film"


def test_cli_render_film_rejects_same_name(tmp_path, monkeypatch):
    a = write_recipe(tmp_path, "a")
    with pytest.raises(SystemExit, match="share the name"):
        CLI.main(["render", a, a, "--force", "--out-dir", str(tmp_path / "out")])


def test_clip_wer():
    script = "We meet at the harbour at nine and count the boats before the rain starts again today"
    assert AG.clip_wer(script, script.upper() + ".") == 0.0
    assert AG.clip_wer(script, script.replace("nine", "five")) == pytest.approx(1 / 17)
    assert AG.clip_wer("", "") == 0.0 and AG.clip_wer("", "hi") == 1.0


def test_compare_one_extra_word_in_seventeen_fails():
    ref = {"wer": 0.0, "lufs": -23.0, "speech_s": 6.0}
    assert AG.compare(ref, {"wer": 0.0, "lufs": -24.9, "speech_s": 6.9})["pass"]
    res = AG.compare(ref, {"wer": 1 / 17, "lufs": -23.0, "speech_s": 6.0})
    assert not res["pass"] and not res["checks"]["wer"]["pass"] and res["checks"]["lufs"]["pass"]
    assert not AG.compare(ref, {"wer": 0.0, "lufs": -25.5, "speech_s": 6.0})["pass"]
    assert not AG.compare(ref, {"wer": 0.0, "lufs": -23.0, "speech_s": 4.5})["pass"]


def test_parse_lufs_text():
    assert AG.parse_lufs("x\n[Parsed_ebur128_0 @ 0x1] Summary:\n\n  Integrated loudness:\n    I:         -23.4 LUFS\n") == -23.4
    assert AG.parse_lufs("no summary") == float("-inf")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_lufs_on_real_tones_20_db_apart(tmp_path):
    def tone(vol):
        wav = tmp_path / f"t{vol}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-af", f"volume={vol}", str(wav)],
                       check=True)
        return AG._lufs(wav)

    assert tone(1.0) - tone(0.1) == pytest.approx(20.0, abs=0.2)


def test_cli_audio_gate_compare(tmp_path, capsys):
    (tmp_path / "r.json").write_text(json.dumps({"wer": 0.0, "lufs": -30.0, "speech_s": 7.0}))
    (tmp_path / "c.json").write_text(json.dumps({"wer": 0.0, "lufs": -31.0, "speech_s": 7.5}))
    with pytest.raises(SystemExit) as e:
        CLI.main(["audio-gate", "compare", str(tmp_path / "r.json"), str(tmp_path / "c.json")])
    assert e.value.code == 0 and json.loads(capsys.readouterr().out)["pass"]


def test_async_save_node_writes_done(tmp_path, monkeypatch):
    fp = types.ModuleType("folder_paths")
    fp.get_output_directory = lambda: str(tmp_path)
    fp.get_save_image_path = lambda prefix, out, w, h: (str(tmp_path / "onegpu"), "clip", 7, "onegpu", prefix)
    api = types.ModuleType("comfy_api.latest")
    api.Types = types.SimpleNamespace(VideoContainer=lambda x: x, VideoCodec=lambda x: x)
    monkeypatch.setitem(sys.modules, "folder_paths", fp)
    monkeypatch.setitem(sys.modules, "comfy_api", types.ModuleType("comfy_api"))
    monkeypatch.setitem(sys.modules, "comfy_api.latest", api)
    spec = importlib.util.spec_from_file_location("onegpu_async_save", ROOT / "comfyui_nodes" / "onegpu_async_save.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "onegpu").mkdir()

    class Video:
        def get_dimensions(self):
            return 576, 1024

        def save_to(self, path, format, codec):
            assert format == "mp4" and codec == "h264"
            Path(path).write_bytes(b"mp4")

    out = mod.OLVSaveVideoAsync().save(Video(), "onegpu/clip")
    item = out["ui"]["olv_async_video"][0]
    assert item == {"filename": "clip_00007_.mp4", "subfolder": "onegpu", "type": "output"}
    done = tmp_path / "onegpu" / "clip_00007_.mp4.done"
    for _ in range(500):
        if done.exists() and done.read_text():
            break
        time.sleep(0.01)
    assert (tmp_path / "onegpu" / "clip_00007_.mp4").read_bytes() == b"mp4"
    assert float(done.read_text().split()[0]) >= 0
    assert mod.NODE_CLASS_MAPPINGS == {"OLVSaveVideoAsync": mod.OLVSaveVideoAsync, "SaveVideoAsync": mod.OLVSaveVideoAsync}
    assert out["ui"]["text"] == [str(tmp_path / "onegpu" / "clip_00007_.mp4")]
