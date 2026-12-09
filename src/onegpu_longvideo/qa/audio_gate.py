"""Speech gate for speed changes (AudioV2 in docs/SPEED.md): score one clip (clip WER vs its script, EBU R128 loudness, VAD speech seconds) on the CPU,
then compare a candidate score with a reference score of the same prompt and seed."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

from .wer import align, normalize

WER_MARGIN = 0.05
LUFS_MARGIN = 2.0
SPEECH_MARGIN_S = 1.0


def clip_wer(script: str, transcript: str) -> float:
    ref, hyp = normalize(script), normalize(transcript)
    if not ref:
        return 0.0 if not hyp else 1.0
    return sum(op != "M" for op, _, _ in align(ref, hyp)) / len(ref)


def parse_lufs(ebur128_stderr: str) -> float:
    m = re.search(r"I:\s+(-?[\d.]+|-inf)\s+LUFS", ebur128_stderr.rsplit("Summary:", 1)[-1])
    return float(m.group(1)) if m else float("-inf")


def compare(ref: dict, cand: dict, wer_margin: float = WER_MARGIN, lufs_margin: float = LUFS_MARGIN, speech_margin_s: float = SPEECH_MARGIN_S) -> dict:
    d_lufs, d_speech = abs(cand["lufs"] - ref["lufs"]), abs(cand["speech_s"] - ref["speech_s"])
    checks = {
        "wer": {"value": round(cand["wer"], 4), "limit": round(ref["wer"] + wer_margin, 4), "pass": cand["wer"] <= ref["wer"] + wer_margin},
        "lufs": {"value": round(d_lufs, 2), "limit": lufs_margin, "pass": d_lufs <= lufs_margin},
        "speech_s": {"value": round(d_speech, 2), "limit": speech_margin_s, "pass": d_speech <= speech_margin_s},
    }
    return {"checks": checks, "pass": all(c["pass"] for c in checks.values())}


def _wav(clip: str | Path, wav: Path) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)


def _lufs(wav: Path) -> float:
    r = subprocess.run(["ffmpeg", "-nostats", "-i", str(wav), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
    return parse_lufs(r.stderr)


def score(script: str, clip: str | Path, model: str = "small", cpu_threads: int = 6) -> dict:
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    from faster_whisper.vad import get_speech_timestamps

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        _wav(clip, wav)
        lufs = _lufs(wav)
        audio, sr = sf.read(str(wav), dtype="float32")
    audio = np.asarray(audio, dtype=np.float32)
    speech_s = sum(s["end"] - s["start"] for s in get_speech_timestamps(audio)) / float(sr)
    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
    segs, _ = m.transcribe(audio, language="en", vad_filter=True, condition_on_previous_text=False, beam_size=5)
    transcript = " ".join(s.text.strip() for s in segs)
    return {"clip": str(clip), "model": model, "transcript": transcript, "wer": clip_wer(script, transcript), "lufs": lufs, "speech_s": round(speech_s, 3)}


def write(result: dict, out: str | Path) -> None:
    Path(out).write_text(json.dumps(result, indent=1))
