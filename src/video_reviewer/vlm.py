"""VLM stages. Talks to any OpenAI-compatible /v1/chat/completions server that accepts video input (for example llama-server with
--video-fps) and falls back to timestamped frame grids (plain images) when the server rejects video.

The video is sent as a data:video/mp4 URI inside an `image_url` part, the form llama.cpp's multimodal server reads. Servers that expect
a `video_url` part need a small change in `_media_part` (one place). Untested here: see docs/VIDEO-REVIEWER.md, section "What is measured".
"""
import base64
import json
import random
import re
import time
import urllib.request
from pathlib import Path

CHECK = """You review {n} consecutive frames ({fps:g} per second, {a:.2f}-{b:.2f} s) of one AI-generated video, in time order.
Judge what happens ACROSS the frames, not each still alone. Check each item and answer only from what you can see:
1 morph: a face, body, hand or object changes shape, size, identity or count between frames
2 pop: something appears or vanishes without a cause
3 motion: a limb or body moves impossibly, jerks, teleports, slides without walking, or freezes while others move
4 physics: contact, gravity, liquids, cloth or collisions look wrong
5 acting: the face or body does not fit the action (dead stare, frozen mouth, wrong emotion)
6 continuity: at a cut, clothing, props, positions, light or identity change between the two shots
Reply in JSON only: {{"findings":[{{"item":1-6,"t_start":s,"t_end":s,"what":"<=15 words","severity":1-3}}],"overall":"ok|minor|bad"}}.
{time_rule} Return an empty list when nothing is wrong. Never describe the whole window as one error."""
SWEEP = """These frames are a sparse sweep of one AI-generated video, in time order: the first and last frame of every shot (S = shot number)
plus a few frames inside long shots. Check: the same character keeps the same face, age, clothes and build across shots; props and
places stay consistent; each shot's last frame leads sensibly into the next shot's first frame. Reply in JSON only:
{"findings":[{"shots":[a,b],"t":s,"what":"<=15 words","severity":1-3}],"overall":"ok|minor|bad"}."""
CONFIRM = """\nA first reviewer reported these candidate findings for this window: {cands}
Check each one yourself. Report only findings you can see. Do not repeat a candidate you cannot see."""


def _b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


def _media_part(out, rel, kind):
    mime = "video/mp4" if kind == "video" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + _b64(Path(out) / rel)}}


def window_prompt(wd, cfg, mode, cands=None):
    rule = (f"Give times in seconds from the start of this clip (0 to {wd['end'] - wd['start']:.1f})." if mode == "video"
            else "Give exact times from the frame labels.")
    txt = CHECK.format(n=wd["frames"], fps=cfg.dense_fps, a=wd["start"], b=wd["end"], time_rule=rule)
    if cfg.hints and wd.get("why"):
        txt += "\nA motion detector measured an event near: " + ", ".join(f"{k} at {v['t']} s" for k, v in wd["why"].items()) + ". Confirm or reject it."
    if cands:
        txt += CONFIRM.format(cands=json.dumps(cands))
    return txt


def window_body(out, wd, cfg, mode, model, cands=None):
    media = _media_part(out, wd["files"]["mp4" if mode == "video" else "grid"], "video" if mode == "video" else "image")
    return {"model": model, "temperature": 0.0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [media, {"type": "text", "text": window_prompt(wd, cfg, mode, cands)}]}]}


def sweep_body(out, rel, model):
    return {"model": model, "temperature": 0.0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [_media_part(out, rel, "image"), {"type": "text", "text": SWEEP}]}]}


def post(url, body, api_key=None, timeout=600.0):
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), h)
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def parse_json(text):
    """first JSON object in a model answer (handles code fences and chatter); None when there is none"""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _call(url, body, cfg):
    t = time.time()
    try:
        j = post(url, body, cfg.api_key, cfg.timeout)
        return {"s": round(time.time() - t, 2), "usage": j.get("usage"), "answer": j["choices"][0]["message"]["content"]}
    except Exception as e:
        return {"s": round(time.time() - t, 2), "error": str(e)[:300]}


def _norm(rec, wd, mode):
    """findings of one answer, in absolute video seconds"""
    j = parse_json(rec.get("answer")) or {}
    off = wd["start"] if mode == "video" else 0.0
    out = []
    for f in j.get("findings") or []:
        try:
            out.append({"item": f.get("item"), "t_start": round(float(f["t_start"]) + off, 2), "t_end": round(float(f.get("t_end", f["t_start"])) + off, 2),
                        "what": str(f.get("what", ""))[:120], "severity": int(f.get("severity", 1))})
        except Exception:
            continue
    return out, j.get("overall")


def _overlap(a, b, pad=1.0):
    return a["item"] == b["item"] and a["t_start"] - pad <= b["t_end"] and b["t_start"] - pad <= a["t_end"]


def run(out, s1, sweep, cfg, log=print):
    """Small-model pass over every window + sweep, optional big-model confirm and audit. Returns a dict for the report."""
    if not cfg.url:
        raise SystemExit("no VLM server: pass --url or set OLV_REVIEW_URL")
    out = Path(out)
    rng = random.Random(cfg.seed)
    mode = cfg.mode
    calls, small = [], {}
    for wd in s1.windows:
        m = mode if mode != "auto" else "video"
        rec = _call(cfg.url, window_body(out, wd, cfg, m, cfg.model), cfg)
        if "error" in rec and mode == "auto" and m == "video":      # fallback: the server does not take video
            log(f"video input failed ({rec['error'][:80]}); falling back to frame grids")
            mode = "grid"
            m = "grid"
            rec = _call(cfg.url, window_body(out, wd, cfg, m, cfg.model), cfg)
        elif mode == "auto":
            mode = "video"
        rec.update({"id": wd["id"], "mode": m, "role": "small"})
        calls.append(rec)
        small[wd["id"]] = _norm(rec, wd, m) if "error" not in rec else ([], None)
    big_url, big = cfg.confirm_url or cfg.url, cfg.confirm_model
    findings = []
    for wd in s1.windows:
        fs, overall = small[wd["id"]]
        for f in fs:
            findings.append({**f, "window": wd["id"], "source": "small", "status": "unconfirmed" if big else "small-only"})
    audit = []
    if big:
        m = mode if mode != "auto" else "video"
        for wd in s1.windows:
            fs, _ = small[wd["id"]]
            clean = not fs
            if clean and rng.random() >= cfg.audit_share:
                continue
            rec = _call(big_url, window_body(out, wd, cfg, m, big, cands=fs or None), cfg)
            rec.update({"id": wd["id"], "mode": m, "role": "confirm" if fs else "audit"})
            calls.append(rec)
            if "error" in rec:
                continue
            bf, _ = _norm(rec, wd, m)
            for f in findings:
                if f["window"] == wd["id"] and f["source"] == "small":
                    f["status"] = "confirmed" if any(_overlap(f, g) for g in bf) else "rejected"
            if clean:
                audit.append({"window": wd["id"], "big_findings": len(bf)})
                for g in bf:
                    findings.append({**g, "window": wd["id"], "source": "big-audit", "status": "missed-by-small"})
    for rel in sweep["files"]:
        rec = _call(big_url if big else cfg.url, sweep_body(out, rel, big or cfg.model), cfg)
        rec.update({"id": Path(rel).stem, "mode": "grid", "role": "sweep"})
        calls.append(rec)
        j = parse_json(rec.get("answer")) or {}
        for f in j.get("findings") or []:
            findings.append({"item": "identity", "t_start": f.get("t"), "t_end": f.get("t"), "shots": f.get("shots"), "what": str(f.get("what", ""))[:120],
                             "severity": f.get("severity", 1), "window": Path(rel).stem, "source": "sweep", "status": "sweep"})
    (out / "vlm_calls.json").write_text(json.dumps(calls, indent=1))
    return {"mode_used": mode, "calls": len(calls), "errors": sum("error" in c for c in calls), "findings": findings,
            "audit": {"windows_checked": len(audit), "windows_with_miss": sum(a["big_findings"] > 0 for a in audit)}}
