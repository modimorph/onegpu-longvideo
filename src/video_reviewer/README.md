# video_reviewer

Motion-aware multi-frame review of a generated video. CPU stage 1 (OpenCV + ffmpeg) always runs; VLM stages run only when `OLV_REVIEW_URL` or `--url` is set and talk to any OpenAI-compatible server.

```bash
pip install -e ".[review]"
olv-review video.mp4 --stage1-only
```

Full guide, diagram, cost estimates, limits and roadmap: [docs/VIDEO-REVIEWER.md](../../docs/VIDEO-REVIEWER.md).
Self-contained: imports nothing from `onegpu_longvideo`.
