"""Merge stage 1 and the VLM stages into report.json and report.md. Findings keep their status; nothing is hidden."""
import json
from pathlib import Path

ITEMS = {1: "morph", 2: "pop", 3: "motion", 4: "physics", 5: "acting", 6: "continuity"}


def build(s1, sweep, vlm=None, tokens=None):
    det = []
    for a, b in s1.freezes:
        det.append({"kind": "freeze", "t_start": round(a, 2), "t_end": round(b, 2), "source": "stage1"})
    for t, m in s1.replays:
        det.append({"kind": "replay", "t_start": t, "t_end": round(t + 1.0, 2), "matches_t": m, "source": "stage1"})
    for b in s1.flagged_bins:
        for k, v in b["why"].items():
            if k in ("flicker",):
                det.append({"kind": k, "t_start": v[1], "t_end": v[1], "z": v[0], "source": "stage1"})
    hints = [{"t": b["t0"], "score": round(b["score"], 1), "why": sorted(b["why"])} for b in s1.flagged_bins]
    rep = {"video": Path(s1.video).name, "duration_s": round(s1.duration, 2), "shots": len(s1.shots), "cuts": len(s1.cuts),
           "deterministic": det, "stage1_hints": hints, "stage1_cpu_s": round(s1.cpu_s, 1),
           "windows": len(s1.windows), "sweep_frames": sweep["frames"], "tokens_est": tokens}
    if vlm:
        rep["vlm"] = {k: vlm[k] for k in ("mode_used", "calls", "errors", "audit")}
        rep["findings"] = sorted(vlm["findings"], key=lambda f: (f.get("t_start") is None, f.get("t_start") or 0))
    return rep


def to_markdown(rep):
    L = [f"# Video review: {rep['video']}", "",
         f"{rep['duration_s']} s, {rep['shots']} shots, {rep['cuts']} cuts. Stage 1 took {rep['stage1_cpu_s']} s on the CPU. "
         f"{rep['windows']} windows, {rep['sweep_frames']} sweep frames. Estimated visual tokens: {rep.get('tokens_est')}.", ""]
    L += ["## Deterministic findings (stage 1, no model)", ""]
    L += [f"- {d['kind']} at {d['t_start']}-{d['t_end']} s" for d in rep["deterministic"]] or ["- none"]
    if "findings" in rep:
        v = rep["vlm"]
        L += ["", "## VLM findings", "", f"Mode {v['mode_used']}, {v['calls']} calls, {v['errors']} errors. "
              f"Audit: the big model re-checked {v['audit']['windows_checked']} clean windows and found a miss in {v['audit']['windows_with_miss']}.", "",
              "| t (s) | item | what | sev | status |", "|---|---|---|---|---|"]
        for f in rep["findings"]:
            it = ITEMS.get(f["item"], f["item"])
            L.append(f"| {f.get('t_start')}-{f.get('t_end')} | {it} | {f['what']} | {f['severity']} | {f['status']} |")
        if not rep["findings"]:
            L.append("| | | no findings | | |")
    else:
        L += ["", "No VLM stage was run (stage 1 only)."]
    L += ["", "Stage-1 hints are review order, not verdicts: in fast-cut styles they flag most deliberate motion too.", ""]
    return "\n".join(L)


def write(out, rep):
    out = Path(out)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    (out / "report.md").write_text(to_markdown(rep))
