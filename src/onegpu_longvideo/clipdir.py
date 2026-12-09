"""Reads a film folder (<film>/assets/, <film>/clipN/prompt.md): per clip the length, the reference files, D2 use and the prompt."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

REF_ROW = re.compile(r"^\|\s*`<(Picture|Audio) (\d+)>`[^|]*\|\s*(assets/[^ |]+)\s*\|", re.M)
VIDEO_ROW = re.compile(r"^\|\s*`<Video 1>`", re.M)
SECONDS_ROW = re.compile(r"^\|\s*Seconds\s*\|\s*([\d.]+)\s*\|", re.M)
PROMPT_BLOCK = re.compile(r"```text\n(.*?)\n```", re.S)


@dataclass
class Clip:
    index: int
    folder: Path
    seconds: float
    prompt: str
    pictures: list[Path] = field(default_factory=list)
    audios: list[Path] = field(default_factory=list)
    d2: bool = False

    @property
    def video(self) -> Path:
        return self.folder / "video.mp4"

    @property
    def record(self) -> Path:
        return self.folder / "render.json"


def parse_prompt_md(text: str, film_dir: Path, index: int, folder: Path) -> Clip:
    seconds = SECONDS_ROW.search(text)
    prompt = PROMPT_BLOCK.search(text)
    if not seconds or not prompt:
        raise ValueError(f"{folder / 'prompt.md'}: needs a '| Seconds | N |' row and a ```text block")
    refs = REF_ROW.findall(text)
    pictures = [film_dir / f for _, f in sorted({(int(k), f) for t, k, f in refs if t == "Picture"})]
    audios = [film_dir / f for _, f in sorted({(int(k), f) for t, k, f in refs if t == "Audio"})]
    return Clip(index, folder, float(seconds.group(1)), prompt.group(1), pictures, audios, bool(VIDEO_ROW.search(text)))


def clip_number(path: Path) -> int:
    m = re.fullmatch(r"clip(\d+)", path.name)
    return int(m.group(1)) if m else -1


def load_film(film_dir: str | Path) -> list[Clip]:
    film_dir = Path(film_dir)
    folders = sorted((p for p in film_dir.iterdir() if p.is_dir() and clip_number(p) > 0 and (p / "prompt.md").exists()), key=clip_number)
    if not folders:
        raise FileNotFoundError(f"{film_dir}: no clipN/prompt.md folders")
    clips = [parse_prompt_md((p / "prompt.md").read_text(), film_dir, clip_number(p), p) for p in folders]
    for c in clips:
        missing = [str(f) for f in c.pictures + c.audios if not f.exists()]
        if missing:
            raise FileNotFoundError(f"clip{c.index}: missing reference files {missing}")
    if clips[0].d2:
        raise ValueError(f"clip{clips[0].index} is the first clip and cannot continue a previous clip (<Video 1>)")
    return clips


def select(clips: list[Clip], spec: str | None) -> list[Clip]:
    if not spec:
        return clips
    wanted: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        wanted.update(range(int(a), int(b or a) + 1))
    return [c for c in clips if c.index in wanted]
