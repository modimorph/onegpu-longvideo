import json

from video_reviewer import Config, analyze
from video_reviewer.cli import main
from video_reviewer.inputs import write_inputs


def test_write_inputs(synth, tmp_path):
    cfg = Config(mask="none")
    s1 = analyze(synth, cfg)
    sweep = write_inputs(synth, s1, cfg, tmp_path)
    for w in s1.windows:
        for rel in w["files"].values():
            assert (tmp_path / rel).stat().st_size > 0
        assert w["tokens_est"]["video_temporal_merge2"] <= w["tokens_est"]["frames_as_images"]
        assert w["tile"][0] % 32 == 0 or w["tile"][1] % 32 == 0
    assert sweep["frames"] >= 6 and sweep["files"]


def test_cli_stage1_only(synth, tmp_path):
    out = tmp_path / "o"
    assert main([str(synth), "--out", str(out), "--stage1-only", "--mask", "none"]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["shots"] == 3 and any(d["kind"] == "freeze" for d in rep["deterministic"])
    assert "No VLM stage was run" in (out / "report.md").read_text()
    assert (out / "signals.npz").exists()


def test_cli_full_without_server_writes_manifest(synth, tmp_path, monkeypatch):
    monkeypatch.delenv("OLV_REVIEW_URL", raising=False)
    out = tmp_path / "o"
    assert main([str(synth), "--out", str(out), "--mask", "none"]) == 0
    man = json.loads((out / "manifest.json").read_text())
    assert man["tokens_est_total"]["video_mode"] <= man["tokens_est_total"]["grid_mode"]
    assert (out / "report.md").exists()


def test_env_vars_configure_the_server(monkeypatch):
    monkeypatch.setenv("OLV_REVIEW_URL", "http://example.invalid:1")
    monkeypatch.setenv("OLV_REVIEW_MODEL", "small-x")
    monkeypatch.setenv("OLV_REVIEW_CONFIRM_MODEL", "big-y")
    c = Config()
    assert (c.url, c.model, c.confirm_model) == ("http://example.invalid:1", "small-x", "big-y")
