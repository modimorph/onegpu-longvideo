"""VLM stage against a fake OpenAI-compatible server (no GPU, no model)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from video_reviewer import Config, analyze
from video_reviewer import vlm as V
from video_reviewer.inputs import write_inputs


def test_parse_json():
    assert V.parse_json('```json\n{"findings": []}\n```') == {"findings": []}
    assert V.parse_json("no json here") is None and V.parse_json(None) is None


def make_server(accept_video, answers):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            url = body["messages"][0]["content"][0]["image_url"]["url"]
            seen.append((body["model"], url.split(";")[0], self.headers.get("Authorization")))
            if url.startswith("data:video") and not accept_video:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"no video"}')
                return
            ans = answers(body["model"], body["messages"][0]["content"][1]["text"])
            out = json.dumps({"choices": [{"message": {"content": ans}}], "usage": {"prompt_tokens": 10}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


@pytest.fixture
def prepared(synth, tmp_path):
    cfg = Config(mask="none")
    s1 = analyze(synth, cfg)
    sweep = write_inputs(synth, s1, cfg, tmp_path)
    return s1, sweep, tmp_path


SMALL = json.dumps({"findings": [{"item": 1, "t_start": 1.0, "t_end": 1.5, "what": "head grows", "severity": 2}], "overall": "bad"})
CLEAN = json.dumps({"findings": [], "overall": "ok"})


def test_video_mode_small_and_big_confirm(prepared):
    s1, sweep, out = prepared
    first = s1.windows[0]["id"]

    def answers(model, text):
        if model == "small":
            return SMALL if f"{s1.windows[0]['start']:.2f}-" in text else CLEAN
        return SMALL   # the big model sees the morph too
    srv, seen = make_server(True, answers)
    cfg = Config(url=f"http://127.0.0.1:{srv.server_port}", model="small", confirm_model="big", api_key="k", audit_share=1.0, mode="auto")
    res = V.run(out, s1, sweep, cfg, log=lambda m: None)
    srv.shutdown()
    assert res["mode_used"] == "video" and res["errors"] == 0
    f = [x for x in res["findings"] if x["window"] == first and x["source"] == "small"]
    assert len(f) == 1 and f[0]["status"] == "confirmed" and f[0]["t_start"] == pytest.approx(s1.windows[0]["start"] + 1.0, abs=0.01)
    assert res["audit"]["windows_checked"] == len(s1.windows) - 1      # every clean window audited at share 1.0
    assert all(a == ("small", "data:video/mp4", "Bearer k") or a[0] == "big" for a in seen)


def test_falls_back_to_grids_when_server_rejects_video(prepared):
    s1, sweep, out = prepared
    srv, seen = make_server(False, lambda m, t: CLEAN)
    cfg = Config(url=f"http://127.0.0.1:{srv.server_port}", model="small", mode="auto")
    res = V.run(out, s1, sweep, cfg, log=lambda m: None)
    srv.shutdown()
    assert res["mode_used"] == "grid"
    assert seen[0][1] == "data:video/mp4" and all(s[1] == "data:image/jpeg" for s in seen[1:])
    assert res["findings"] == []


def test_big_model_rejects_a_false_alarm(prepared):
    s1, sweep, out = prepared
    srv, _ = make_server(True, lambda m, t: SMALL if m == "small" else CLEAN)
    cfg = Config(url=f"http://127.0.0.1:{srv.server_port}", model="small", confirm_model="big", audit_share=0.0)
    res = V.run(out, s1, sweep, cfg, log=lambda m: None)
    srv.shutdown()
    small = [f for f in res["findings"] if f["source"] == "small"]
    assert small and all(f["status"] == "rejected" for f in small)


def test_no_server_is_a_clear_error(prepared):
    s1, sweep, out = prepared
    with pytest.raises(SystemExit):
        V.run(out, s1, sweep, Config(url=None))
