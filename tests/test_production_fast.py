"""production-fast recipe = the measured research arm; film folders, D2 chaining, the GPU lock and the per-clip time log."""
import csv
import dataclasses
import json
import os
from pathlib import Path

import pytest

from onegpu_longvideo import clipdir, film
from onegpu_longvideo import recipe as R
from onegpu_longvideo import workflow as W
from onegpu_longvideo.comfy import async_save_item, step_times
from onegpu_longvideo.gpulock import GPUBusy, GPULock, require_idle_queue

ROOT = Path(__file__).resolve().parents[1]
PF = ROOT / "configs" / "production-fast.yaml"


def pf(**kw):
    return dataclasses.replace(R.load(PF), **kw)


def test_production_fast_is_the_research_graph_node_for_node():
    research = json.loads((ROOT / "tests" / "data" / "research_n6_pipe_graph.json").read_text())
    g = W.build("PROMPT", pf(width=576, height=1024, frames=379, image_refs=["ref0.png", "ref1.png"]), output_prefix="olv/fixture")
    assert g == research


def test_production_fast_settings():
    rc = R.load(PF)
    assert (rc.steps, rc.sampler, rc.guidance, rc.attention, rc.vsa_keep_percent) == (6, "euler", 1.0, "vsa", 10.0)
    assert (rc.realism, rc.turbo, rc.identity_strength, rc.ffn_chunk_tokens) == (0.0, 0.0, 0.0, 0)
    assert (rc.width, rc.height, rc.frames) == (1024, 576, 362)
    g = W.build("x", rc)
    classes = {n["class_type"] for n in g.values()}
    assert "LoraLoaderModelOnly" not in classes and "CFGGuider" not in classes and "FLChunkFFN" not in classes
    assert g["guider"]["inputs"]["model"] == ["bsa", 0] and g["sigmas"]["inputs"]["model"] == ["shift", 0]
    assert g["save"]["class_type"] == "SaveVideoAsync" and g["vdec"]["class_type"] == "VAEDecodeTiled"
    assert not g["cond"]["inputs"]["prompt"].startswith("r34l1sm")


def test_unknown_async_node_rejected():
    with pytest.raises(ValueError, match="save_async_node"):
        R.Recipe(save_async_node="Other")


def test_several_audio_refs_and_d2():
    g = W.build("x", pf(image_refs=["a.png"], ref_audios=["v1.wav", "v2.wav"]))
    assert g["cond"]["inputs"]["ref_audios.ref_audio_1"] == ["aud1", 0] and g["aud1"]["inputs"]["audio"] == "v2.wav"
    d = W.add_ref_video(g, "olv/prev.mp4")
    assert "rv0" not in g
    assert d["rv0t"] == {"class_type": "ImageFromBatch", "inputs": {"image": ["rv0c", 0], "batch_index": -124, "length": 124}}
    assert d["cond"]["inputs"]["ref_videos.ref_video_0"] == ["rv0t", 0] and W.validate(d) == []
    e = W.encode_graph(d)
    assert {"rv0", "rv0c", "rv0t", "aud0", "aud1", "img0", "clip", "vvae", "avae", "cond", "encout"} == set(e)
    with pytest.raises(ValueError):
        W.add_ref_video(g, "x.mp4", frames=100)


def test_async_save_item_both_nodes():
    assert async_save_item({"olv_async_video": [{"filename": "a.mp4", "subfolder": "s", "type": "output"}]})["filename"] == "a.mp4"
    item = async_save_item({"text": ["C:\\ComfyUI\\output\\olv\\film_clip1_00001_.mp4"]})
    assert item == {"filename": "film_clip1_00001_.mp4", "subfolder": "olv", "type": "output"}
    with pytest.raises(RuntimeError):
        async_save_item({})


def test_step_times_reads_finished_bars():
    lines = ["  0%|          | 0/6 [00:00<?, ?it/s]", "100%|##########| 6/6 [01:18<00:00, 13.11s/it]", "62%|###  | 5/8 [14:24<08:35, 171.80s/it]"]
    assert step_times(lines) == [13.11]


PROMPT_MD = """| Field | Value |
|---|---|
| Seconds | {sec} |

| Label | File |
|---|---|
| `<Picture 1>` = `<Subject 1>` | assets/place.png |
| `<Picture 2>` = `<Subject 2>` | assets/hero.png |
| `<Audio 1>` (S1) | assets/voice-hero.wav |
{video}
```text
clip {n} prompt
```
"""


def make_film(tmp_path, n=2):
    film_dir = tmp_path / "demo"
    (film_dir / "assets").mkdir(parents=True)
    for f in ("place.png", "hero.png", "voice-hero.wav"):
        (film_dir / "assets" / f).write_bytes(b"x")
    for i in range(1, n + 1):
        (film_dir / f"clip{i}").mkdir()
        video = "| `<Video 1>` | last 124 frames of the previous clip (D2) |" if i > 1 else ""
        (film_dir / f"clip{i}" / "prompt.md").write_text(PROMPT_MD.format(sec=15 if i < n else 10, video=video, n=i))
    return film_dir


def test_load_film(tmp_path):
    clips = clipdir.load_film(make_film(tmp_path, 3))
    assert [c.index for c in clips] == [1, 2, 3] and [c.d2 for c in clips] == [False, True, True]
    assert clips[0].pictures[1].name == "hero.png" and clips[0].audios[0].name == "voice-hero.wav" and clips[2].seconds == 10
    assert clips[1].prompt == "clip 2 prompt"
    assert [c.index for c in clipdir.select(clips, "1,3")] == [1, 3] and len(clipdir.select(clips, "2-3")) == 2


def test_load_film_errors(tmp_path):
    film_dir = make_film(tmp_path, 2)
    (film_dir / "assets" / "hero.png").unlink()
    with pytest.raises(FileNotFoundError, match="hero.png"):
        clipdir.load_film(film_dir)


class FakeClient:
    def __init__(self):
        self.calls, self.graphs, self.n = [], [], 0

    def free(self):
        self.calls.append("free")

    def unload(self):
        self.calls.append("unload")

    def upload(self, path, name, subfolder):
        self.calls.append(f"upload {name}")
        return f"{subfolder}/{name}"

    def queue(self, g):
        self.n += 1
        self.graphs.append(g)
        self.calls.append("encode" if "encout" in g else "render")
        return f"p{self.n}"

    def wait(self, pid, timeout_s=0):
        return {"status": {"messages": [["execution_start", {"timestamp": 0}], ["execution_success", {"timestamp": 8000}]]}}

    def result(self, pid, g, dest, timeout_s=0):
        Path(dest).write_bytes(b"mp4")
        return {"prompt_id": pid, "exec_s": 88.3, "save_s": 5.5, "remote_file": "x.mp4"}

    def log_lines(self):
        return ["100%|##| 6/6 [01:13<00:00, 12.16s/it]"]


def test_render_chain_order_d2_times_and_resume(tmp_path):
    film_dir = make_film(tmp_path, 2)
    clips = clipdir.load_film(film_dir)
    cli, captions, times = FakeClient(), [], tmp_path / "TIMES.csv"
    res = film.render_chain(cli, clips, R.load(PF), tag="demo", times_csv=times, on_clip=lambda p, c: captions.append((p, c)),
                            settle_s=0, log=lambda m: None)
    renders = [g for g in cli.graphs if "encout" not in g]
    assert cli.calls[0] == "free" and cli.calls.count("unload") == 2
    order = [c for c in cli.calls if c in ("unload", "encode", "render")]
    assert order == ["unload", "encode", "render", "unload", "encode", "render"]
    assert "rv0" not in renders[0] and renders[1]["rv0"]["inputs"]["file"] == "olv/demo_clip1.mp4"
    assert renders[0]["cond"]["inputs"]["length"] == 362 and renders[1]["cond"]["inputs"]["length"] == 243
    assert renders[1]["aud0"]["inputs"]["audio"] == "olv/demo_voice-hero.wav"
    assert sum(c.startswith("upload demo_hero.png") for c in cli.calls) == 1
    assert clips[0].video.read_bytes() == b"mp4" and json.loads(clips[1].record.read_text())["d2"] is True
    assert captions[0][1] == "demo clip 1: 15.08 s video, generated in 88.3 s (1024x576, 362 frames, production-fast)"
    assert captions[1][1].endswith("(1024x576, 243 frames, production-fast, D2)")
    rows = list(csv.reader(times.open()))
    assert rows[0] == ["asset", "job", "settings", "seconds", "phase"] and rows[1][0] == "demo_clip1" and rows[1][3] == "88.3"
    assert "6 steps euler BasicGuider VSA 10 % no LoRA" in rows[2][2] and "D2" in rows[2][2]
    assert res["clips"][1]["s_per_it"] == 12.16
    again = FakeClient()
    res2 = film.render_chain(again, clips, R.load(PF), tag="demo", settle_s=0, log=lambda m: None)
    assert [c.get("skipped") for c in res2["clips"]] == [True, True] and "render" not in again.calls


def test_render_chain_retries_generation_errors(tmp_path):
    clips = clipdir.load_film(make_film(tmp_path, 1))

    class Flaky(FakeClient):
        def result(self, pid, g, dest, timeout_s=0):
            if self.calls.count("render") < 2:
                raise RuntimeError("ComfyUI execution error")
            return super().result(pid, g, dest, timeout_s)

    cli = Flaky()
    film.render_chain(cli, clips, R.load(PF), tag="demo", settle_s=0, log=lambda m: None)
    assert cli.calls.count("render") == 2 and clips[0].video.exists()


def test_gpu_lock(tmp_path):
    path = tmp_path / "gpu.lock"
    with GPULock(path, "a"):
        assert json.loads(path.read_text())["pid"] == os.getpid()
        with pytest.raises(GPUBusy):
            GPULock(path, "b").acquire()
    assert not path.exists()
    path.write_text(json.dumps({"pid": 2 ** 22 + 12345, "host": __import__("socket").gethostname()}))
    with GPULock(path, "c"):
        assert json.loads(path.read_text())["owner"] == "c"


def test_idle_queue_required():
    class Q:
        def __init__(self, n):
            self.n = n

        def queue_size(self):
            return self.n

    require_idle_queue(Q(0))
    with pytest.raises(GPUBusy):
        require_idle_queue(Q(1))
