#!/bin/bash
# run_short.sh <spec.yaml> <out_dir> : one vertical Short end to end, resume-safe (docs/SHORTS.md).
#   1 render every scene (olv short-render, up to 4 passes; finished scenes are skipped)
#   2 SPAN x2 + resize to 1080x1920 per scene (olv upscale; skipped when SPAN_WEIGHTS is empty)
#   3 join on the narration clock (olv short-join; needs <out_dir>/voice/voice.wav + timing.json from olv short-voice)
#   4 motion per scene + CPU review of the final (olv motion, olv-review --stage1-only)
# Run it detached so it survives the terminal: nohup tools/shorts/run_short.sh spec.yaml out/my-short > /dev/null 2>&1 &
# Environment (all optional): RECIPE (default configs/shorts/cel_vertical.yaml), COMFY_URL, SPAN_WEIGHTS (path to the SPAN x2 weights),
#   BED (music bed wav), CAPTIONS (ASS file), GPU_LOCK (a lock file: the script refuses to start if it exists, holds it while the GPU works).
# One GPU job at a time: do not start a second Short while one renders.
set -u
spec="$1"; out="$2"
recipe="${RECIPE:-configs/shorts/cel_vertical.yaml}"
mkdir -p "$out/scenes" "$out/scenes_up" "$out/review"
log="$out/run.log"
say() { echo "$(date +%T) $*" | tee -a "$log"; }

if [ -n "${GPU_LOCK:-}" ]; then
  if [ -e "$GPU_LOCK" ]; then say "GPU_LOCK $GPU_LOCK exists: another GPU job runs. Stop."; exit 2; fi
  echo "run_short $$ $(date +%T)" > "$GPU_LOCK"; trap 'rm -f "$GPU_LOCK"' EXIT
fi

olv short-check "$spec" --recipe "$recipe" >> "$log" 2>&1 || { say "spec check failed (see $log)"; exit 1; }
n=$(python3 -c "import sys, yaml; print(len(yaml.safe_load(open(sys.argv[1]))['scenes']))" "$spec")

for try in 1 2 3 4; do
  olv short-render "$spec" --recipe "$recipe" --out-dir "$out/scenes" >> "$log" 2>&1 && break
  say "render pass $try incomplete"; sleep 20
done
have=$(ls "$out"/scenes/scene*.mp4 2>/dev/null | wc -l | tr -d ' ')
[ "$have" -ge "$n" ] || { say "only $have of $n scenes rendered. Stop."; exit 1; }
say "RENDER_DONE $n scenes"

clips="$out/scenes"
if [ -n "${SPAN_WEIGHTS:-}" ]; then
  python3 -c "from onegpu_longvideo.comfy import ComfyClient; ComfyClient().free()" >> "$log" 2>&1 || true   # free ComfyUI VRAM before the upscale
  for f in "$out"/scenes/scene*.mp4; do
    dst="$out/scenes_up/$(basename "$f")"
    [ -s "$dst" ] || olv upscale "$f" "$dst" "$SPAN_WEIGHTS" --width 1080 --height 1920 >> "$log" 2>&1 || say "upscale failed: $f"
  done
  clips="$out/scenes_up"
  say "UPSCALE_DONE"
fi
[ -n "${GPU_LOCK:-}" ] && rm -f "$GPU_LOCK"   # the rest is CPU only

if [ -s "$out/voice/timing.json" ]; then
  final="$out/final.mp4"
  args=(--clips "$clips" --voice-dir "$out/voice" --out "$final")
  [ -n "${BED:-}" ] && args+=(--bed "$BED")
  [ -n "${CAPTIONS:-}" ] && args+=(--captions "$CAPTIONS")
  olv short-join "$spec" "${args[@]}" >> "$log" 2>&1 && say "JOIN_DONE $final" || say "join failed (see $log)"
  [ -s "$final" ] && olv-review "$final" --stage1-only --out "$out/review/final" >> "$log" 2>&1
else
  say "no $out/voice/timing.json: join skipped (make the narration first, then rerun; rendered scenes are kept)"
fi
olv motion "$out"/scenes/scene*.mp4 > "$out/review/motion.jsonl" 2>> "$log"
say "DONE"
