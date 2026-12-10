# Vertical history Shorts (9:16)

A second flow next to the long one-shot flow. It makes a 55-90 s vertical Short about a true story: a narrator tells it, and a hand-inked cartoon cel look carries the picture.
Each scene is one continuous 9-15 s clip from FastH3 Omni. The narration clock joins the clips. Reframe cuts inside each clip keep the pace up without a new drawing per cut.

Status, in plain words:
- The recipe and the numbers below come from four Shorts that we rendered on 29-30 Nov 2026 (one 24 GB RTX 4090, n = 1 per clip).
- Those runs used the same graph builder (`workflow.build`, `Recipe`) through small driver scripts. This page packages those scripts as `olv short-*` commands with no machine paths.
- The ported commands pass CPU tests on synthetic media (`tests/test_shorts.py`). **The GPU path of `olv short-render` has not run since the port.** Render one scene first (`--only 1`) before a whole Short.
- No videos ship with this flow. All characters in the full-mode examples are invented. The cel example tells a documented event from 1518.

## Flow

```mermaid
flowchart LR
    S["spec YAML<br/>story, narration,<br/>scenes, prompts"] --> C["olv short-check<br/>gates, prompts, graphs<br/>(no GPU)"]
    C --> A["stills and anchors<br/>(your image model)"]
    A --> R["olv short-render<br/>one Omni clip per scene<br/>576x1024, resume-safe"]
    S --> N["narrator<br/>one wav per sentence"]
    N --> V["olv short-voice<br/>voice.wav + timing.json"]
    R --> U["olv upscale<br/>SPAN x2 to 1080x1920"]
    U --> J["olv short-join<br/>narration clock, reframe cuts,<br/>ducked clip audio, -14 LUFS"]
    V --> J
    J --> Q["olv motion + olv-review<br/>(CPU)"]
```

| # | Step | Command | Status | Gate |
|---|---|---|---|---|
| 1 | Story and script | write the spec (examples in `configs/shorts/examples/`) | manual | Facts from 2+ sources in the spec. Hook sentence first, turn near 45 % of the length, one-line stinger. |
| 2 | Spec check | `olv short-check <spec> --out check/` | automated | Scenes 5-15 s, narration present, prompt at most 600 words, camera move differs from the scene before. It writes every prompt and graph for inspection. Narration longer than the clip is a warning (estimate at 160 wpm). |
| 3 | Stills and anchors | your image model | manual | One 9:16 start still per scene (cel mode). One character sheet per recurring character; crop one anchor image from it. Draw each start still from the anchor (a reference edit), not from text only. Main character large, head and hands in frame, lower third free of faces (captions). |
| 4 | Render | `olv short-render <spec> --out-dir out/scenes` | automated, GPU path untested since the port | One clip per scene. Finished scenes are skipped, so a rerun resumes. A clip shorter than 95 % of its length is rejected (a truncated file once passed). ComfyUI's own time per scene goes to `times.json`. |
| 5 | Narration | `python tools/shorts/narrate_voxcpm.py <spec> out/tts`, then `olv short-voice out/tts --out out/voice` | partly | One wav per sentence, in spec order, fixed seed. `timing.json` holds each sentence start. |
| 6 | Upscale | `olv upscale out/scenes/scene01.mp4 out/scenes_up/scene01.mp4 <SPAN x2 weights> --width 1080 --height 1920` | automated | Free ComfyUI VRAM first. The measured runs used a standalone script with the same SPAN x2 weights; `olv upscale` on vertical clips is untested. |
| 7 | Join | `olv short-join <spec> --clips out/scenes_up --voice-dir out/voice --out out/final.mp4 [--bed bed.wav] [--captions caps.ass]` | automated (CPU tests only) | Each clip fills its narration slot: slowed by at most 1.15x, else trimmed. If the slot is still longer, the last frame holds and the result lists the held seconds. Reframe cut every ~3.3 s, alternating the full frame and a 1.3x punch-in on the upper centre. Narrator on top, clip audio at 0.3 and side-chain ducked under it, optional bed ducked too, loudness -14 LUFS, true peak -1.5 dB. |
| 8 | Review | `olv motion out/scenes/*.mp4`, `olv-review out/final.mp4 --stage1-only` | automated (CPU) | Camera-removed motion over 5 % of pixels per scene (see below). Stage-1 review: shots, freezes, replays, flicker ([VIDEO-REVIEWER.md](VIDEO-REVIEWER.md)). |

`tools/shorts/run_short.sh <spec> <out_dir>` runs steps 2, 4, 6, 7 and 8 in order. Run it detached (`nohup ... &`): it survives a closed terminal, resumes after errors, and skips finished scenes. `GPU_LOCK=<file>` makes it refuse to start while another GPU job holds the lock.

## Spec

One YAML file per Short. The format is in the docstring of `src/onegpu_longvideo/shorts.py`. There are two prompt modes:

- **cel** (measured): you write a short, time-coded scene text (`0-4 s: ..., 4-8 s: ...`). The builder wraps it as follows: reference line, cel look, fixed counts, scene text, camera move, acting, "no text". `<Picture 1>` is the scene's start still. `<Picture 2>` is the character anchor, and the same anchor goes into every scene. Example: `configs/shorts/examples/dancing-plague.yaml` (the spec of Short C below).
- **full** (prepared, not rendered): you write each scene prompt in full, with its own palette, cast lines and beats. `refs` lists the images in `<Picture N>` order. Examples: `noon-shadow-earth.yaml`, `molasses-wave.yaml`.

## Recipe (cel mode, as rendered)

| Setting | Value |
|---|---|
| Model | FastH3 Omni int8, card graph: Euler, 8 steps, guidance 1.0 (`BasicGuider`), shift 12 / 3 |
| LoRA | realism 0.3; no identity LoRA, no turbo LoRA |
| Attention | VSA keep 10 % |
| Size | 576x1024 native, 24 fps, frames from `frames_for_seconds`; then SPAN x2 to 1080x1920 |
| Seed | 7329 for every scene |
| Scene length | 9-15 s, 5-7 scenes per Short |
| References | start still + one character anchor in every scene |
| Camera | one named move per scene, rotated through six patterns (push-in + pan reveal, over-the-shoulder dolly, high angle, zoom out, tracking, low angle + whip-pan) |
| Audio | the clip's own sound is kept and ducked under the narrator |

Config: `configs/shorts/cel_vertical.yaml`. The prop clause in `FIX` is shorter than in the run: we dropped two story-specific prop examples.

## Measured

Render time is ComfyUI's own time per scene, one run per scene. **Other model servers sat idle in VRAM on the same GPU during the 30 Nov runs, so treat those numbers as contaminated.**

| Short | Scenes | Clip seconds | Size | Omni render total | Per clip | Peak VRAM (MiB) | Final length | Motion (meanabs / % px > 20) |
|---|---|---|---|---|---|---|---|---|
| A, first cut | 7 | 81 | 704x1280 (4) + 448x768 (3) | about 1780 s | 142-303 s (704x1280), 86-319 s (448x768) | 20421-23899 | 80.9 s | 11.3 / 14.2 |
| A, cel prompt | 7 | 81 | 576x1024 | 804 s | 95-135 s | 16878-18734 | 80.9 s | 13.9 / 17.3 |
| B | 6 | 72 | 704x1280 | 2934 s | 198-666 s | 23267-23828 | 74.4 s | 13.3 / 16.9 |
| C (example spec) | 7 | 72 | 576x1024 | 873 s | 88-273 s | 17538-23784 | 73.3 s | 16.7 / 21.3 |
| D | 5 | 62 | 576x1024 | 593 s | 88-148 s | 17754-19714 | 63.2 s | 13.8 / 18.6 |

- 576x1024: 88-148 s per 9-15 s clip, 9.6-12.1 s of render per second of video. One outlier took 273 s and peaked at 23,784 MiB.
- 704x1280: up to 666 s per clip at a 23,828 MiB peak, about 41 s of render per second of video in Short B. The likely cause is spill into shared memory. This is not proven. Use 576x1024 and SPAN x2.
- SPAN x2 to 1080x1920: about 7-14 s of GPU per clip, with one cold 300 s outlier.
- Motion: meanabs is the mean absolute difference per pixel (0-255) after removing the camera move. The second number is the share of pixels that change by more than 20 levels. Earlier versions of our own Shorts scored 1.8 % (stills with a slow zoom) and 7.5 % (a 3 s image-to-video test shot). Gate: over 5 % per scene.
- Total GPU per Short at 576x1024: 10-15 min of render plus 1-2 min of upscale. The narrator took about 3 min for 15-17 sentences (VoxCPM, earlier run). The join is CPU only and was not timed in the final form.

## Known problems

- **Resolution**: 704x1280 nearly fills the 24 GB card and runs 3-6x slower per clip than 576x1024. The cause is not proven.
- **Wrong character**: in Short D, a scene about a second character showed him in the hero's look, because the hero line names the hero in every scene. Write the reference line per scene, or use full mode with per-scene `refs`.
- **Stray props**: Short B scene 1 has a prop that no prompt asked for. We did not re-render: each clip renders once, and fixes go into the next Short.
- **Inside-shot changes** (from a VLM review of an earlier cut, not checked by eye): the size of a group changes between 4 and 6, a held object turns into another object, a face changes to another person. The prompts now name exact counts and fixed props. How much that helps is untested.
- **Camera moves**: in that review, 4 of 20 windows showed a named camera move and 16 of 20 were static eye-level shots. The rotation was the fix. We have not measured how often the model obeys the named move.
- **Narrator pace**: the measured narrator ran at 171-197 wpm over voiced time, against the 160 wpm plan. `short-check` uses 160 wpm, so its narration warnings are estimates.
- **Character lines**: the join always ducks clip audio under the narrator. A scene with a spoken character line (marked `character_line` in the full-mode examples) needs a narrator gap there. This is not built.
- **Captions**: `short-join` burns in an ASS file you supply. This flow has no caption generator yet (word times from an ASR run are the planned input).
- **VLM review**: a big VLM flagged morphs in 20 of 22 windows of clean hand-drawn footage, and a small one flagged none in 67 windows. Use VLM notes as "look here", never as pass/fail. Stage 1 of the reviewer is CPU only and measured.
- **Licences**: you bring the video model, the SPAN weights, the image model and the TTS model, and you accept each licence. The Omni licence has territory limits.
