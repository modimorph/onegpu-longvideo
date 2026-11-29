"""Settings. Every VLM setting can come from a flag or from an environment variable (no host or model name is built in)."""
import os
from dataclasses import dataclass, field


def _env(name, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


@dataclass
class Config:
    # stage 1 (CPU)
    fps: float = 12.0            # analysis frame rate
    width: int = 160             # analysis width in px
    z: float = 4.0               # robust z threshold for a flag
    mask: str = "auto"           # 'auto' (find a burned-in caption band), 'none', or 'y0,y1' as shares of height
    faces: bool = False          # optional Haar face-count blips (weak on stylised faces)
    ref_signals: list = field(default_factory=list)   # signals.npz of reference videos
    ref_q: float = 99.5          # reference percentile used as the flag threshold
    # windows
    cover: str = "all"           # 'all': shot-aligned windows over the whole video; 'flagged': only a budget of stage-1 windows
    budget: float = 0.30         # 'flagged' only: max share of running time watched densely
    win_min: float = 3.0
    win_max: float = 5.0
    dense_fps: float = 4.0       # 4 = llama-server --video-fps default
    tile: int = 288              # short side of a dense frame (multiple of 32)
    sweep_tile: int = 192
    sweep_every: float = 3.0
    px_per_token: int = 32       # Qwen3-VL: patch 16 x merge 2 = 32; Qwen2.5-VL: 28
    # VLM
    url: str = field(default_factory=lambda: _env("OLV_REVIEW_URL"))                    # e.g. http://localhost:8080
    model: str = field(default_factory=lambda: _env("OLV_REVIEW_MODEL", "vlm"))         # dense (small) model name
    confirm_url: str = field(default_factory=lambda: _env("OLV_REVIEW_CONFIRM_URL"))    # defaults to url
    confirm_model: str = field(default_factory=lambda: _env("OLV_REVIEW_CONFIRM_MODEL"))  # big model; empty = no confirm pass
    api_key: str = field(default_factory=lambda: _env("OLV_REVIEW_API_KEY"))
    mode: str = "auto"           # 'video', 'grid' or 'auto' (try video, fall back to grid on the first error)
    audit_share: float = 0.20    # share of small-model-clean windows the big model re-checks (measures the small model's misses)
    hints: bool = False          # tell the VLM what stage 1 measured (risk: anchoring)
    timeout: float = 600.0
    seed: int = 0
