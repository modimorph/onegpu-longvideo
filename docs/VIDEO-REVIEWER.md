# Video reviewer: a second pair of eyes that watches motion

> Optional add-on. It reads a finished video file. It does not touch the long-video pipeline and imports nothing from it.
> Status: stage 1 (CPU) is tested and measured. The model stages (VLM) are implemented and unit-tested against a fake server, but **their GPU numbers are estimates, not measurements**.

A still-frame reviewer cannot see a head that grows over half a second, a hand that slides instead of walking, or a character whose face changes at a cut. Each of those lives *between* frames. This tool looks at short runs of frames at once.

## The idea in one picture

```mermaid
flowchart TD
    V["video.mp4"] --> S1["Stage 1, CPU only<br/>12 fps, 160 px: cuts, caption mask,<br/>flow, warp residual, luma, freeze, replay"]
    S1 --> DET["Deterministic findings<br/>freeze, replay, flicker, cut list"]
    S1 --> WIN["Shot-aligned windows, 3-5 s<br/>each ranked by its stage-1 score"]
    S1 --> SW["Sweep grid<br/>first + last frame of every shot"]
    WIN --> IN["Per window: 4 fps, 288 px MP4<br/>(fallback: timestamped frame grid)"]
    IN --> SMALL["Small VLM, every window<br/>one question list, times required"]
    SMALL -->|"findings"| BIG["Big VLM confirm<br/>+ random 20% of clean windows (audit)"]
    SW --> BIG2["Big VLM identity check<br/>across shots"]
    BIG --> REP["report.json + report.md"]
    BIG2 --> REP
    DET --> REP
```

Think of it as three readers. A fast clerk (stage 1) cuts the film into scenes and notes the mechanical faults. A junior reviewer (small VLM) watches every scene. A senior reviewer (big VLM) re-checks what the junior flagged, and spot-checks some scenes the junior passed, so you learn how much the junior misses.

## Run it

```bash
pip install -e ".[review]"            # opencv + numpy; ffmpeg must be on PATH
olv-review video.mp4 --stage1-only    # CPU only: shots, freezes, replays, flicker -> report.md
olv-review video.mp4                  # also writes window MP4s, grids, sweep, manifest.json (still no model)

# with a model server (any OpenAI-compatible endpoint; llama-server needs --video-fps for video input)
export OLV_REVIEW_URL=http://localhost:8080
export OLV_REVIEW_MODEL=<small vision model name>
export OLV_REVIEW_CONFIRM_MODEL=<big vision model name>     # optional second stage
olv-review video.mp4 --out review/
```

Same thing as `python -m video_reviewer video.mp4`. Every setting is a flag or an `OLV_REVIEW_*` variable: `URL`, `MODEL`, `CONFIRM_URL`, `CONFIRM_MODEL`, `API_KEY`. Nothing is built in. `--mode auto` (default) sends video and falls back to frame grids if the server rejects it; force one with `--mode video|grid`. `--cover flagged --budget 0.3` watches only the best 30% of the time (cheaper, see the table).

Python use:

```python
from video_reviewer import Config, analyze
s1 = analyze("video.mp4", Config(mask="auto"))
print(s1.cuts, s1.freezes, s1.windows[0])
```

## What it can and cannot detect

| Defect | Stage 1 (CPU) | VLM, video windows | VLM, sweep grid |
|---|---|---|---|
| Hard cuts and shot list | yes (measured) | n/a | n/a |
| Freeze / held frame | yes | yes | no |
| Replay (generator loops a segment) | yes | no | no |
| Brightness flicker | yes (caption band masked) | partial | no |
| Fast morph (under 0.5 s) | flags it, cannot tell it from a whip pan | partial (2-frame merge) | no |
| Slow morph, size change, pop-in | flags only | yes (expected) | no |
| Impossible motion, sliding, teleport | noisy flag | yes (expected) | no |
| Acting (face fits the line) | no | yes, faces small in wide shots | no |
| Shot hand-over continuity | cut times: yes | yes when the cut is inside the window | yes |
| Cross-shot identity drift | no | no | yes (add a reference image for more) |

"Expected" means the design says so and no labelled test set has confirmed it yet. Small vision models are weak at fine artifacts; treat a finding as a lead for a human, not a verdict. The report keeps every status (`confirmed`, `rejected`, `missed-by-small`) so nothing is hidden.

## What is measured, and what is not

Measured on a CPU (a laptop), 15 short portrait videos of 81-200 s:

| Test | Result |
|---|---|
| Stage-1 speed | 5.7-19 s per video for the signals; 14-31 s with all window files |
| Cut detector vs a hand-made shot list | 33 shots found, 33 in the list |
| Caption-band auto-mask | found in 10 of 15 videos; it stops caption swaps from faking flicker |
| Stage 1 as an error filter | **does not work in fast-cut styles**: per-video z-scores flagged 43% of 1-s bins in our film and 65-78% in 14 professional references (whip pans, push-ins). Thresholds calibrated on 13 references missed our one known morph |

So stage 1 is used as a shot splitter, a caption masker, a review-order ranker and a deterministic checker. It does not decide where the VLM looks (`--cover all` is the default for that reason).

Not measured: any VLM number. The model stages were never timed on a GPU for this repo, and whether a given server accepts the `data:video/mp4` form is untested. Run it on your server and trust your own numbers.

## Cost per 1-minute video (ESTIMATES)

Assumptions, all unmeasured: Qwen3-VL-style tokenizer, 32 px per token side, so a 288x512 tile is 144 tokens and video mode merges 2 frames (72 tokens per frame). A 27B Q4 model on one 24 GB GPU at about 1,500 tok/s prefill and 35 tok/s decode; a 4B model at about 8,000 and 120. A call is about 400 prompt tokens and 150 answer tokens. The "tokens" column is computed by the tool for its own windows (`manifest.json`, `tokens_est`); the seconds are estimates.

| Design | Frames | Visual tokens | Calls | GPU seconds (est.) | Sees motion? |
|---|---|---|---|---|---|
| One call per frame, 640 px, every 5 s | 24 | 17k | 24 | ~120 | No |
| One call per frame, 20 per 5 s | 240 | 173k | 240 | ~1,190 | No |
| 12 calls of 20 frames, 640 px | 240 | 173k | 12 | ~190, needs 16k+ context | Yes, diluted |
| **This tool: video windows + sweep** | 240 + ~45 | ~17k + 3k | ~19 | ~100 big only, ~60 small + big confirm | Yes |
| Same, frame-grid fallback | 240 + ~45 | ~41k | ~19 | ~115 | Yes |
| `--cover flagged` (30% of the time) + sweep | ~72 + ~45 | ~9k | ~8 | ~42 | Inside the budget only |
| Stage 1 alone | 720 at 12 fps | 0 | 0 | 0 (CPU, 5-16 s) | Signals only |

On a local GPU, tokens are cheap. The limits are context length, VRAM and accuracy, which drops on long inputs. Decode dominates many-call designs, so fewer, richer calls win.

## Example report

Real output of `olv-review synth.mp4 --stage1-only` on the 12 s synthetic clip the tests generate (three shots, hard cuts at 4 s and 8 s, a planted freeze from 5.5 s to 7.0 s):

```text
# Video review: synth.mp4

12.0 s, 3 shots, 2 cuts. Stage 1 took 1.0 s on the CPU. 3 windows, 0 sweep frames. Estimated visual tokens: None.

## Deterministic findings (stage 1, no model)
- freeze at 5.54-6.88 s

No VLM stage was run (stage 1 only).
```

With a model server, a section like this is added. The values below show the **format** only; they are not output from a real run:

```text
## VLM findings
Mode video, 13 calls, 0 errors. Audit: the big model re-checked 2 clean windows and found a miss in 0.

| t (s) | item | what | sev | status |
|---|---|---|---|---|
| 43.2-44.0 | morph | head grows over the landscape | 2 | confirmed |
| 18.5-19.0 | acting | mouth frozen while speaking | 1 | rejected |
```

Output files: `report.md`, `report.json`, `manifest.json` (windows, tokens, shots), `signals.npz`, `windows/` (MP4, grid and motion heat-map per window), `sweep/`, `vlm_calls.json`.

## Layout, tests, limits of the code

- Code: `src/video_reviewer/` (own package, own entry point `olv-review`). Tests: `tests/video_reviewer/`, run with the normal `pytest -q`; they build a tiny video with ffmpeg and a fake server, and need no GPU. Without OpenCV or ffmpeg they skip.
- The only core-repo edits: an optional `review` extra and the `olv-review` script in `pyproject.toml`, and one README line.
- The sibling `qa.stage2` module in the core pipeline checks flagged windows of one specific pipeline. This tool is general: any video file in, a report out.

## Roadmap (we keep improving it)

1. **Measure it.** Build a small labelled set (30-50 shots: morphs, pop-ins, drifts, clean windows) and report recall and false alarms per mode. Until then, no accuracy claim.
2. **Time the GPU stages** and replace the estimate columns above with measured numbers.
3. **Identity lane:** a character reference image next to the sweep grid, or embeddings of character crops (the DINO subject-consistency idea). Most real defects we saw were cross-shot drift, which a motion pass does not catch.
4. **Motion grid to the VLM** (already written to disk as `*_motion.jpg`, not sent yet): test whether it raises recall on small morphs.
5. **One question per error type**, cached prefix: published work on localising generated-video errors reports a large gain from splitting the question.
6. **A `video_url` request form** for servers that want it, next to the current `image_url` data-URI form.
