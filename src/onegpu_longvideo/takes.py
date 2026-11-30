"""Flow step 6, best of several seeds: rank takes by the `olv wer --out` JSON of each (CPU only).

Order: no window above the limit first, then fewest invented words, then lowest mean window WER, then the earliest take.
A take passes only if every window is 0 (the flow gate), so `ok` can be False for every take; the best one is still named.
"""
from __future__ import annotations

import json
from pathlib import Path


def score_take(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    win = d.get("win_wer") or []
    inv = sum(int(w.get("invented", 0)) for w in d.get("windows", []))
    return {"file": str(path), "max_win_wer": max(win) if win else 1.0, "mean_win_wer": (sum(win) / len(win)) if win else 1.0,
            "invented": inv, "last_word_s": d.get("last_word_s"), "ok": bool(win) and all(x == 0 for x in win)}


def pick(paths: list[str]) -> dict:
    rows = [score_take(p) for p in paths]
    order = sorted(range(len(rows)), key=lambda i: (not rows[i]["ok"], rows[i]["invented"], rows[i]["mean_win_wer"], i))
    return {"best": order[0], "best_file": rows[order[0]]["file"], "ok": rows[order[0]]["ok"], "takes": rows}
