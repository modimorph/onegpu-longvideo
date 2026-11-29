"""video_reviewer: motion-aware multi-frame review of generated video.

Separate from the long-video pipeline: it imports nothing from onegpu_longvideo and only reads a finished video file.
Stage 1 runs on a CPU (OpenCV + ffmpeg). The optional VLM stages talk to any OpenAI-compatible server.
Docs: docs/VIDEO-REVIEWER.md
"""
from .config import Config
from .stage1 import Stage1, analyze

__all__ = ["Config", "Stage1", "analyze"]
__version__ = "0.1.0"
