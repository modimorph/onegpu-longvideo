# production-fast: the measured fast stack as one recipe, and the film command

`configs/production-fast.yaml` is the exact render graph of the production arm measured in [SPEED.md](SPEED.md) (rounds 3-5, "n6": 88.25 s steady per 15.8 s clip at 576x1024 on one RTX 4090). `olv film` renders a film folder clip by clip with it, with D2 chaining, one GPU job at a time and a time log per clip.

## 1. The recipe, node by node

The test `tests/test_production_fast.py::test_production_fast_is_the_research_graph_node_for_node` builds the recipe at the research shape (576x1024, 379 frames, two reference images) and asserts that the graph is equal, node for node and input for input, to the gated research graph (`tests/data/research_n6_pipe_graph.json`; only the prompt text, the two image names and the output prefix are replaced).

The table compares four graphs read from the ComfyUI history (`tools/graph_diff.py`): the research arm, this recipe, and two graphs of an earlier film run that used a separate script. Rows that are equal in all four (UNET, text encoder, shift 12/3, seed, sampler node, audio decode) are left out.

| Node | Research arm (n6, gated) | `production-fast` | Earlier film script, first try (821.7 s) | Earlier film script, second try (96.6 s) |
|---|---|---|---|---|
| Guider | `BasicGuider` (one forward per step) | `BasicGuider` | `CFGGuider` cfg 0.9 + `ConditioningZeroOut` negative (two forwards per step) | `BasicGuider` |
| Steps (`BasicScheduler`, simple) | 6 | 6 | 8 | 6 |
| Sampler | euler | euler | res_multistep | euler |
| Attention | `BlockSparseAttention` VSA keep 10 %, min_tokens 12288, sink exact_kv_and_rows | same | none (dense) | same as research |
| LoRAs | none | none | Turbo 0.5 + realism 0.8 | none |
| Video VAE | int8 convrot | int8 convrot | fp16 | int8 convrot |
| Video decode | `VAEDecodeTiled` 512/64, temporal 64/8 | same | `VAEDecode` (untiled) | `VAEDecode` (tile inputs ignored) |
| Save | `SaveVideoAsync` (encode on a thread) | `SaveVideoAsync` | `SaveVideo` | `SaveVideoAsync` |
| Shape and references (width x height) | 576x1024 (vertical 9:16), 379 frames, 2 images | the film's shape: 1024x576 (landscape 16:9), frames from each clip's seconds; images, voices, D2 video | 1024x576, 362 frames, 3 images + voice | same as first try |

What made the first film try 9.3x slower than the research arm (821.7 s vs 88.25 s): two forwards per step (CFG 0.9), 8 steps instead of 6, dense attention instead of VSA 10 %, and memory spill into shared system memory beside the other GPU tenants (measured during that render: 22.9 GB dedicated + 20.6 GB shared). The LoRAs and the fp16 VAE also differ from the measured arm.

**LoRAs.** The measured and gated arm has no Turbo and no realism LoRA, so `production-fast` has none. A recipe that adds them is a different arm and needs its own speed and quality gates.

Server side, as measured: ComfyUI 0.41 started with `--cache-lru 64` (`configs/comfyui_flags.txt`), **without** `--fast fp16_accumulation` (no gain on this graph, and it changes the sample: SPEED.md round 1), and the async save node installed (`comfyui_nodes/onegpu_async_save.py` registers `SaveVideoAsync`).

## 2. Film folder and command

```
<film>/assets/            reference images (.png/.jpg) and voices (.wav)
<film>/clipN/prompt.md    a "| Seconds | N |" row, reference rows, an optional <Video 1> row, the prompt in a ```text block
```

Reference rows look like `` | `<Picture 1>` = `<Subject 1>` | assets/place.png | `` and `` | `<Audio 1>` (S1) | assets/voice-a.wav | ``. A row that starts with `` | `<Video 1>` `` marks a D2 clip: the last 124 frames of the previous clip's `video.mp4` become `<Video 1>` (`workflow.add_ref_video`: `LoadVideo` -> `GetVideoComponents` -> `ImageFromBatch` with index -124). The prompt text itself must already describe `<Video 1>`.

```bash
olv film path/to/film --server http://127.0.0.1:8188 --times TIMES.csv --on-clip "notify {file} {caption}"
```

Per clip, in this order: unload models, encode the conditioning (encode-only graph, same node ids), render (the conditioning comes from the `--cache-lru` cache), wait for the async save's `.done` file, download to `clipN/video.mp4`, write `clipN/render.json` (ComfyUI execution time, encode time, save time, the tqdm step rate, the full graph), append one CSV row (`asset,job,settings,seconds,phase`), run the `--on-clip` hook with a caption such as `film clip 2: 15.08 s video, generated in 104.2 s (1024x576, 362 frames, production-fast, D2)`. The size in the caption is width x height read from the saved file with `ffprobe` (the recipe's size when `ffprobe` is missing); `render.json` keeps both, and a mismatch is logged. Finished clips (video + record) are skipped on a rerun. A generation error is retried up to 3 times; nothing is re-rendered for quality.

One GPU job at a time: `olv film` holds an exclusive lock file (`--lock`, default `~/.cache/onegpu-longvideo/gpu.lock`) and refuses to start while the ComfyUI queue is not empty.

Several films, restarts and the final file:

```bash
olv film films/a films/b --server http://127.0.0.1:8188 --attempts 4 --retry-wait 20 --join --on-final "notify {file} {caption}"
olv join films/a
```

- Films render one after another, each with its folder name as the tag. `--attempts N` restarts a film after an error (a dropped tunnel, a ComfyUI restart, a busy lock); finished clips are skipped, so a restart resumes at the unfinished clip. A film that still fails after N attempts is reported and the next film starts; the command exits non-zero at the end.
- `--join` joins each finished film into `<film>/final/<tag>.mp4`: ffmpeg concat in clip order, libx264 crf 17, yuv420p, AAC 160 kb/s, no overlap and no crossfade. `olv join <film>` does the same on its own (CPU only). Both write `<tag>.json` beside the file (clips, length, measured size, summed ComfyUI render time) and run the `--on-final` hook with the caption `<tag>: <seconds> s video from <n> clips, generated in <render seconds> s (<width>x<height>, plain concat, crf 17)`.
- A process crash ends the loop; rerun the same command, or wrap it in a shell loop, to resume.

**Why D2 films cannot pre-encode every clip first.** The H3 text encoder reads the reference video, so clip N's conditioning needs clip N-1's pixels. Each D2 clip therefore pays an unload, a text-encoder load and encode, and a DiT reload before its render. Section 3 measures what that costs.

## 3. Measured: one clip without D2, one with D2

Setup: the same GPU, server and other tenants as SPEED.md (ComfyUI 0.41 with `--cache-lru 64`, small LLM and ASR servers holding about 7 GB of VRAM). Fixture: the research prompts p1 and p2 at the research shape (576x1024, 379 frames, two reference images, seed 7329), so the numbers compare with SPEED.md. One `olv film` run, two clips: clip 1 without D2, clip 2 continuing clip 1 (D2: its last 124 frames as `<Video 1>`). One timed run per lane, no warm-up: in a D2 film every clip runs after an unload, so both clips pay the DiT load, as a film does. Times are ComfyUI execution timestamps on the GPU host.

| Clip | Render (exec) | Step rate (tqdm) | Encode (unload + text encoder + refs) | Async save | Wall per clip |
|---|---|---|---|---|---|
| 1, no D2 | **97.9 s** | 12.80 s/it | 15.0 s | 5.48 s | 122.3 s |
| 2, D2 | **214.7 s** | 32.28 s/it | 31.1 s | 5.54 s | 255.7 s |

- **Same graph, same output.** Clip 1 decodes to the same video and audio MD5 as the gated research render of p1 (Gate A, bit-exact). The recipe is the research arm, and this package now renders it.
- **No D2: 97.9 s,** 10.9 % over the 88.25 s steady figure and 4 % over the research cold first clip (94.1 s, which also pays the DiT load). Steps run at 12.80 s/it vs 12.16 s/it steady in round 5.
- **D2 overhead, measured: +116.8 s render (2.19x) and +16.1 s encode per clip.** The step rate goes from 12.80 to 32.28 s/it at 100 % utilisation and about 408 W, so the GPU is computing, not waiting on memory. Likely cause (hypothesis, untested): the 124 reference frames add about a third more tokens (37 latent frames beside 112), and `sink_conditioning: exact_kv_and_rows` runs every reference token dense, so attention is no longer mostly sparse. Deciding tests, each with the V-look and AudioV2 gates because each changes the sample: a shorter tail (39 or 73 frames), a smaller tail (half size), or a sink setting that keeps exact keys but sparse rows for the video reference; a one-step profile first.
- A 9-clip D2 film at this shape: 97.9 + 8 x 214.7 = 1,815 s (30 min) of renders plus about 4 min of encodes (estimate from one run of each lane; a 1024x576, 362-frame film shape with more references is untested here).

## 4. Driving a remote GPU host

When the GPU host does not accept HTTP from your machine, forward the port over SSH and point `olv` at the local end:

```bash
ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 8188:127.0.0.1:8188 gpu-host
olv film path/to/film --server http://127.0.0.1:8188
```

The times are ComfyUI's own `execution_start` to `execution_success` on the GPU host, so the tunnel does not change them. If the tunnel drops, the render on the host continues; rerun the same command after the tunnel is back: finished clips are skipped (the interrupted clip renders again).
