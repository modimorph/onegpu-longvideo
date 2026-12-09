# Speeding up a 21 B audio-video DiT on one 24 GB GPU: 1.56x, and what did not work

Scope: the video render only (FastH3 Omni int8, 15.8 s clips at 576x1024, with the in-clip audio). Five rounds of tests in December 2026.
Every number below is a measured ComfyUI execution time from one run per lane, unless the text says "estimate" or "untested".

**Result:** a steady clip in a multi-clip film went from **137.28 s to 88.25 s (1.56x)**. Four levers did it: 6 steps instead of 8, the DiT kept resident between clips, the text conditioning encoded first and kept by ComfyUI's LRU cache, and an encode-on-a-thread save node.
**2x with no quality loss was not reached.** The fastest arm (64.0 s, 2.14x) failed the face and speech lines. Every lever that cut DiT work hurt the in-clip audio or the faces first.

## 1. Setup

| Item | Value |
|---|---|
| GPU | one RTX 4090, 24 GB, power limit 450 W (steady steps run at the power cap), PCIe 4.0 x16 |
| Host | Windows 11, native (WDDM), 128 GB RAM |
| Software | ComfyUI 0.41, torch 2.14 (CUDA 13.0) |
| Other GPU tenants | small LLM and ASR servers holding 2.8-9.3 GB of VRAM (they matter: rounds 4 and 5) |
| DiT | `fasth3_omniref_8step_pruned_int8_convrot` (21.2 GB file, int8 weights, 50 blocks, step-distilled for 8 steps) |
| Text encoder | Qwen3-VL 32B Q4_K_M GGUF (13.9 GB): does not fit beside the DiT |
| Decoders | int8 video VAE (tiled 512/64, temporal 64/8), fp32 audio VAE |
| Graph | 576x1024, 379 frames (15.8 s at 24 fps), Euler, `BasicGuider` (one forward per step), shift 12 video / 3 audio, VSA keep 10 %, two reference images, seed 7329 |

How a render is timed: ComfyUI's own `execution_start` to `execution_success` (what `olv render` reports as `exec_s`), read on the GPU host. One warm-up when the lane is cold, then one timed run. Spread comes from different prompts and seeds, not from repeats.

## 2. Where the time goes

Baseline, one 8-step render, models freed before it (140.19 s in this run; the 137.28 s reference is the mean of 12 clean 8-step renders over 3 prompts and seeds 7329-7333):

| Stage | Before | After (steady clip in a film) |
|---|---|---|
| Text encoder load + text/reference encode | 13.5 s | 0 s inside the render (pre-encoded: 14.2 s for the first clip, 8.0 s later, before the renders) |
| Sampling step 1 (includes the DiT stream-in) | 21.1 s | about 15.4 s (DiT resident, conditioning cached) |
| Sampling, later steps | 7 x 12.1 s | 5 x 12.1 s |
| Video VAE decode (int8, tiled) | 12.2 s | 11.3 s |
| Audio decode | 0.3 s | 0.3 s |
| Save (x264 encode) | 5.3 s | about 6 s, on a thread, off the critical path |
| **Render** | **137.3-140.2 s** | **88.25 s** |

```mermaid
flowchart LR
  subgraph Before["Before: about 137 s per clip, every clip"]
    B1["free models"] --> B2["TE load + encode<br/>13.5 s"] --> B3["step 1 + DiT stream<br/>21.1 s"] --> B4["steps 2-8<br/>7 x 12.1 s"] --> B5["VAE decode<br/>12.2 s"] --> B6["save x264<br/>5.3 s"]
  end
  subgraph After["After: 88.3 s steady render"]
    A0["free once per film"] --> A1["unload, pre-encode every clip<br/>kept by --cache-lru 64"] --> A2["step 1, DiT resident<br/>about 15.4 s"] --> A3["steps 2-6<br/>5 x 12.1 s"] --> A4["VAE decode<br/>11.3 s"] --> A5["async save thread<br/>next clip starts"]
  end
```

Profile of one steady DiT forward at the production shape (576x1024x379, 6 steps, VSA 10 %, `torch.profiler`; forward 13.39 s profiled, 12.04 s unprofiled):

| Bucket | Time | Share |
|---|---|---|
| int8 GEMM | 5.76 s | 43.4 % |
| VSA sparse attention | 4.58 s | 34.5 % |
| Elementwise and other | 1.61 s | 12.1 % |
| Host-to-device copies (weight streaming) | 1.33 s | 10.0 % |
| Idle | 0.11 s | 0.8 % |

Speed of light (arithmetic estimate): about 69 k video tokens; linears 2 x 21e9 x 69e3 = 2.9e15 int8 ops at about 660 TOPS = 4.4 s; sparse attention at 10 % keep about 3.1 s at 165 TFLOP/s. Ideal about 7.5 s per step against 12.1 s measured (62 %). The GPU is near busy all the time (idle 0.8 %) and at its power cap. After the system levers, the DiT is about 87 % of a steady render, so 2x needs fewer or cheaper DiT forwards.

## 3. Method

- One change per step on top of the current best stack. Same seeds, same prompts, same graph otherwise.
- Every gate was written before the first candidate it judges, and a miss meant revert, not a looser gate.

| Gate | For | Pass rule |
|---|---|---|
| **A: same sample** | levers that must not change the output (caching, residency, save, decoders) | decoded video and audio MD5 equal to the reference render. Fallback lines: SSIM (luma) mean >= 0.93 and min >= 0.85; LPIPS mean <= 0.10, max <= 0.18; motion ratio 0.85-1.15; log-mel L1 <= 4.0 dB; level <= 2.0 dB. Decoder swaps: PSNR >= 40 dB against the baseline decode of the same latent |
| **B, round 2: equal quality** | levers that change the sample (steps, sparsity, low-res steps) | 3 prompts x 2 seeds. Identity (CLIP ViT-B/16 image cosine to the character sheet) >= baseline - 0.02; CLIP text score >= baseline - 1.0; per-pair motion ratio, log-mel L1 and level inside bands taken from 30 seed pairs of the baseline itself (motion 0.531-1.882, log-mel <= 18.57 dB, level <= 7.87 dB) |
| **V-look** | the same levers, after B | L1 = Gate B r2 plus a hard Whisper line (no jump of more than 5 heard words against the baseline clip of the same prompt and seed). L2 = motion-aware reviewer stage 1 ([VIDEO-REVIEWER.md](VIDEO-REVIEWER.md)): flagged 1-s bins per clip <= calibration mean + 2 SD (13.16). L3a = face washout: share of face-box pixels with luma >= 235 <= max of 15 baseline clips (0.172). L3b = face-luma histogram Wasserstein <= the baseline seed-pair maximum. L3c = face identity >= baseline - 0.02. L3d = lower-face haze <= baseline maximum (0.345). L4 = an engineer looks at every clip, frame by frame |
| **AudioV2: scripted speech** | every sample-changing lever, from round 5 | 2 scripted-dialogue prompts (17 words each), reference = 8 steps on the same stack. faster-whisper small int8 on the CPU (VAD on, no previous-text conditioning), EBU R128 loudness, VAD speech seconds. PASS = WER <= ref + 0.05, \|dLUFS\| <= 2, \|d speech s\| <= 1, on both prompts. One word is 0.059 WER, so no extra word error passes. Tool: `olv audio-gate` |

Two calibration lessons:
- The first per-pair lines of Gate B were tighter than the model's own seed noise. The baseline at seed 7330 against seed 7329 failed 4 of 5 lines. So the bands now come from baseline seed pairs. A power check showed the bands catch only gross breaks (a frozen clip, audio 40 dB quieter, near-silence), which is why V-look and AudioV2 exist.
- A blind VLM A/B judge picked the first-shown clip in 32 of 36 calls. With both orders, its baseline-vs-baseline score was 0.694 (needs 0.5 +- 0.1). It was not used for video.

## 4. Results per round

### Round 1: screens

Speed-ups in this table are against a same-day parity render of the baseline graph (139.11 s).

| Lever | Time | vs 139.11 s | Gate | Verdict |
|---|---|---|---|---|
| DiT resident (no `/free` between renders) | 133.53 s | 1.04x | A: MD5 equal | **keep** |
| 6 steps | 112.97 s | 1.23x | first Gate B: failed by a hair on lines tighter than seed noise | retested in round 2 |
| `--fast fp16_accumulation` | 137.98 s | 1.008x | A: a different sample (SSIM 0.60, LPIPS 0.35) | revert: the DiT runs int8 GEMMs; only the VAE decode gained (12.52 to 11.36 s) |
| Bigger VAE tiles | decode 11.82 vs 11.74 s | 1.00x | identical | revert |
| SelfLift low-res steps with a pixel anchor | 138.77 s | 1.00x | - | revert: the anchor (full decode + re-encode) cost 33.5 s |
| SelfLift with the learned latent lift | 107.10 s | 1.30x | B: identity 0.695 vs 0.723 | revert, retested later |

The `--fast fp16_accumulation` result differs from an earlier test on another graph (160.4 to 135.7 s, [NATIVE.md](NATIVE.md)). This repo's `configs/comfyui_flags.txt` no longer sets it; it sets `--cache-lru 64`, the measured production flag. On the int8 DiT at 576x1024 it is not a speed lever, and it changes the sample, so do not mix renders with and without it when you compare.

### Round 2: fixed gates

| Lever | Time | vs 137.28 s | Gate | Verdict |
|---|---|---|---|---|
| **6 steps** | 112.46 s (mean of 6) | 1.22x | B r2 PASS (identity 0.707 vs 0.713, CLIP 29.53 vs 29.55) | **keep** |
| 6 steps + DiT resident | 108.81 s | 1.26x | A: MD5 equal to the freed render | **keep** |
| 6 steps + SelfLift lift at step 3/6, scale 0.5 | 92.48 s | 1.48x | B r2 PASS, but **a face washed out white** at 2.5 s in one clip | held, failed in round 3 |
| 4-step adapters on disk (pi-Flow H3 4- and 2-step) | not run | - | - | blocked: the adapter body maps to Omni by rename, but it replaces the output head (`proj_out` [96, 5376] vs Omni [3072, 5376]), needs a newer ComfyUI and its own sampler, and was distilled on a different trunk |
| AnyFlow 4-step LoRA | not run | - | - | out of scope: rank-256 LoRA with its own flow-map head and sampler, trained on another base model: a model swap |

### Round 3: toward 2x

SelfLift scale sweep (6 steps, learned lift; one known washout clip):

| Arm | Washout L3a max (limit 0.172) | Look |
|---|---|---|
| lift at 3/6, scale 0.5 | 0.487 FAIL | face washout 2.5-3 s |
| lift at 2/6, scale 0.5 | 0.339 FAIL | pale faces |
| lift at 3/6, scale 0.75 | 0.007 PASS | natural |
| lift at 2/6, scale 0.75 | 0.045 PASS | natural |

The lift **scale** sets the washout, not the number of low-res steps. At 576x1024 the latent is 36x64; at scale 0.5 a face is a few latent cells. Low-res step time: 3.4 s at 0.5, 6.9-7.2 s at 0.75, 12.15 s at full size.
At scale 0.75 the faces were fine, but every arm failed V-look L1 on speech: one prompt lost 6-11 LU, and Whisper heard 2 of 10 words. Best of them: lift at 4/6, scale 0.75, **72.0 s steady (1.91x), FAIL**.

System levers (all bit-exact, Gate A: MD5 equal):

| Lever | Result | Verdict |
|---|---|---|
| Pre-encode + `--cache-lru 64` | removes 5.6-7.6 s of text encode and about 5 s of DiT reload per clip | **keep** |
| Default ComfyUI cache instead of LRU | keeps only the previous prompt's results: the second clip's conditioning was gone after the third encode | replaced by the LRU |
| Async save node | about 6 s per clip off the critical path | **keep** |
| fp16 video VAE | 25.1-26.8 s vs 11.3 s for int8 | revert |
| Untiled int8 VAE | 10.98 vs 11.3 s (noise) | revert |
| Alternative VAE decoder (Sol-H3-VAE) | 11.04 vs 11.42 s; PSNR 38.70 dB (min 33.46) | **FAIL Gate A** (< 40 dB) and no gain |
| SPAN x2 upscale beside the next render | 21.9 GB dedicated + 18.1 GB shared; render stalled over 5 min at 110 W | fail: upscale after the renders |

Film of 3 clips on the final stack (6 steps + resident + pre-encode + async save): encodes 14.90 / 5.82 / 5.83 s, renders 94.11 / 88.33 / 88.44 s, **101.55 s per clip end to end (1.35x)**.
Finding: the inline text encode is not bit-stable across VRAM states. One clip decoded to a different sample (PSNR 18.2 dB, same composition) with the same graph; the cache path is bit-exact. Cause unverified (suspect: the GGUF encoder under partial offload).

### Round 4: production apply and the last step cut

| Item | Result | Verdict |
|---|---|---|
| Apply the stack to the production server, film of 3 | first try: the second encode stalled **446 s** (text encoder 15.4 GB + staged VAE beside 6.8 GB of other tenants = VRAM spill; 91 W at 100 % util) | fixed: unload models (keep the cache) before each encode |
| Apply, fixed | encodes 14.2 / 8.0 / 8.0 s; renders 93.9 / 88.3 / 88.2 s; 107.3 s per clip wall incl. downloads; MD5 equal to the test install, 3 of 3 | **live** |
| 5 steps | 76.15 s steady (**1.80x**) | **FAIL**: Whisper 10 to 3 words; loudness -34.1 LUFS vs -29.4 (8 steps) and -31.7 (6 steps) |
| Pause the other GPU tenants | 88.14 vs 88.33 s | no gain (0.1 %): steady steps are power-capped |

Loudness trend on one clip: 8 steps -29.4, 6 steps -31.7, 5 steps -34.1 LUFS. Six steps passed every line, but it is already 2.3 LU quieter on that clip.

### Round 5: scripted speech gate, profile, sparser attention

| Arm (on 6 steps) | Steady render | vs 137.28 / 88.25 s | AudioV2 | V-look |
|---|---|---|---|---|
| 6 steps (production, control) | 89.31 s | 1.54x / 0.99x | PASS | passed in round 4 |
| VSA keep 7 % | 84.74 s | 1.62x / 1.04x | **FAIL** (one extra word on one prompt) | - |
| VSA keep 5 % | 82.63 s | 1.66x / 1.07x | PASS | **FAIL, marginal**: identity 0.6930 vs line 0.6932; Whisper 10 to 4 words on one clip |
| SelfLift 4/6 x0.75 | 72.13 s | 1.90x / 1.22x | PASS | failed in round 3 |
| SelfLift 4/6 x0.75 + VSA 5 % | 68.65 s | 2.00x / 1.29x | PASS | **FAIL**: washout 0.2211; Whisper 10 to 1 |
| SelfLift 5/6 x0.75 + VSA 5 % | **64.03 s** | **2.14x** / 1.38x | PASS | **FAIL**: washout 0.2457; Whisper 10 to 1 |
| same + baseline audio noise | 64.26 s | 2.14x | not run | **FAIL**: murmur back (10 to 7) but washout 0.2777, haze 0.3702 |

- Sparser VSA does not scale linearly: keep 7 % saved 0.60 s per step, keep 5 % saved 1.01 s (selection and dense rows stay).
- SelfLift audio audit (source read of the node and ComfyUI's sampler): the audio latent stays full size and gets every step, and the audio scale handoff is correct. But the initial noise is drawn per stream from one generator, video first, so a smaller video latent shifts the audio noise. Earlier "same seed" speech comparisons compared two different audio samples. Fixing that brought the murmur back but did not fix the face washout.
- Under AudioV2 (scripted dialogue) the round-3 SelfLift arm passes. The earlier speech failure came from a murmur-only clip with no script. Both signals are kept: they catch different damage.
- **Regional `torch.compile`** (inductor on the 50 blocks, on top of VSA 5 %): 4 tries, all failed before step 1. Dynamo cannot trace the sparse-attention kernel (`__dlpack__` in the kernel package). With that kernel kept eager, inductor failed on symbolic sizes (`torch.Size([s13, s68])`), also with static shapes forced. No speed number.
- The encode stall came back with 9.3 GB of other tenants: 312-430 s per text-encoder reload, even after an unload. With a 13.9 GB encoder on a 24 GB card, other tenants are the main film-level risk.
- Every sampling call pays about 3 s extra on its first step (the DiT is re-prepared for dynamic VRAM). Untested lever.

## 5. Use the passing levers in this repo

All four are opt-in. The repo defaults stay as they were. The recipe `configs/production-fast.yaml` holds all four as the exact measured graph, and `olv film` runs it clip by clip: [PRODUCTION-FAST.md](PRODUCTION-FAST.md).

| Setting | How | Measured | Gate |
|---|---|---|---|
| 6 steps | `steps: 6` in the recipe | 137.28 to 112.46 s per clip (1.22x) | B r2 PASS, AudioV2 PASS, V-look PASS; a different sample per seed; one clip 2.3 LU quieter |
| DiT resident | do not free models between renders: `olv render a.yaml b.yaml c.yaml` queues every clip back to back; `--free-first` frees once before the first | 139.11 to 133.53 s alone (1.04x) | A: MD5 equal |
| Text conditioning reuse | start ComfyUI with `--cache-lru 64` (`tools/pc/serve_comfy.ps1 -Extra "--cache-lru 64"`), then `olv render ... --pre-encode` | removes 5.6-7.6 s encode per clip from the render | A: MD5 equal |
| Async save | copy `comfyui_nodes/onegpu_async_save.py` into `ComfyUI/custom_nodes/`; `save_async: true` and `upscale_in_graph: false` in the recipe | about 6 s per clip off the critical path | A: MD5 equal |

```yaml
steps: 6
save_async: true
upscale_in_graph: false
```

```bash
olv render clip1.yaml clip2.yaml clip3.yaml --pre-encode --free-first --out-dir out/
```

`--pre-encode` unloads models before each encode-only graph (`workflow.encode_graph`: the same node ids and inputs as the render, plus a `PreviewAny` output). Without the unload, one encode stalled for 446 s. The renders then hit the cached conditioning, and the DiT loads once. The command prints the encode and render time of each clip and the wall time per clip, and appends one `render_film` row to `timings.jsonl`. Upscale after all renders (`olv upscale`), not beside one.

**Why 6 steps is an option, not the default.** Our gates covered 15.8 s clips at 576x1024. The repo's published samples are 30 s talking heads at 720p, where speech past 15 s is already the weak point ([LIMITATIONS.md](LIMITATIONS.md)), and 6 steps lowered loudness by 2.3 LU on one clip. Untested on 30 s speech: gate it with `olv wer` before you switch.

**What is not verified here.** The levers were measured with an equivalent client on the same graph. This package's multi-clip path (`olv render` with several recipes, `--pre-encode`, the async node) has CPU tests only and has not rendered on a GPU yet. The RAM cost of `--cache-lru 64` was not measured (the host had 128 GB).

## 6. Speech gate tool

```bash
pip install -e ".[qa]"
olv audio-gate score script.txt ref_8steps.mp4 --out ref.json
olv audio-gate score script.txt cand_6steps.mp4 --out cand.json
olv audio-gate compare ref.json cand.json      # exit 0 = PASS
```

The V-look gate is not shipped: it needs a face detector, CLIP, the reviewer and per-project calibration clips. Its lines and limits are in section 3. The reviewer stage it uses is `olv-review`.

## 7. Open ideas (hypotheses, none measured on this stack)

| Idea | Estimate | Risk | Deciding test |
|---|---|---|---|
| Feature caching across steps (EasyCache, MagCache, TeaCache, FirstBlockCache) | 1.2-1.4x on sampling; EasyCache gave 1.35x on sampling in an earlier 10 s test | reports say it hurts the audio; only 6 forwards left | one run per threshold + V-look + AudioV2 |
| Text encoder on the CPU, overlapped with sampling | about 107 to 92 s per film clip | none if the embeddings are bit-equal; the GGUF encoder is not bit-stable today | film of 3 + MD5. Our CPU-only instance failed to load the VAE |
| Sample all clips, then decode all, then one warm upscale process | removes the step-1 premium of later clips (about 3 s) | none (bit-exact) | 2 clips, step-1 time and MD5 |
| Sigma subsets of the 8-step grid at 5 forwards | 76 s if speech holds | speech | V-look + AudioV2 |
| Video-only sparsity or video-FFN residual caching (audio and references kept full) | unknown | medium | V-look + AudioV2 |
| Tune the int8 linear path (cuBLASLt or CUTLASS int8 on SM89, FFN chunk sweep) | GEMM is 43 % of a step | none if bit-exact | micro-bench the top 2 shapes, then one render |
| Raise the power limit (the board allows 480 W) | 1.05-1.1x | none | one run |
| An Omni-specific 4-step student trained with an audio-video loss | about 1.5x on top | unknown until trained | days of training, then every gate |
| Render 360 frames instead of 379 | tokens -4.5 % | changes scene timing | one run |

Lesson: on this model the in-clip audio breaks before the picture does. Gate every sample-changing lever on scripted speech, not only on the look.
