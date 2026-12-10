"""Command line: olv plan | calibrate | graph | render | film | join | upscale | lint | wer | audio-gate | camera | edit | flow-check | profiles
| short-check | short-render | short-voice | short-join | motion (vertical Shorts, docs/SHORTS.md)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import prompt as P
from . import recipe as R
from . import workflow as W
from .frames import tokens


def _prompt_for(rc: R.Recipe, cfg_path: str, override: str | None) -> str:
    pf = override or rc.prompt_file
    if not pf:
        sys.exit("no prompt: set prompt_file in the recipe or pass --prompt")
    p = Path(pf)
    if not p.is_absolute():
        p = Path(cfg_path).parent / p
    return p.read_text().strip()


def cmd_graph(a):
    rc = R.load(a.recipe)
    g = W.build(_prompt_for(rc, a.recipe, a.prompt), rc, output_prefix=f"onegpu/{rc.name}")
    errs = W.validate(g)
    if errs:
        sys.exit("graph errors:\n" + "\n".join(errs))
    out = json.dumps(g, indent=1)
    if a.out:
        Path(a.out).write_text(out)
        print(json.dumps({"graph": a.out, "nodes": len(g), "tokens": tokens(rc.frames, rc.width, rc.height), "custom_nodes": W.uses_custom_nodes(g)}))
    else:
        print(out)


def _render_dests(rc: R.Recipe, out_dir: Path) -> tuple[Path, Path | None]:
    if rc.upscale_in_graph:
        return out_dir / f"{rc.name}_{int(rc.upscale_to[1])}p.mp4", out_dir / f"{rc.name}_raw.mp4"
    return out_dir / f"{rc.name}_raw.mp4", None


def _render_graph(path: str, override: str | None, force: bool) -> tuple[R.Recipe, dict]:
    rc = R.load(path)
    pr = _prompt_for(rc, path, override)
    problems = P.lint(pr, rc.frames / 24)
    if problems and not force:
        sys.exit(f"{path}: prompt lint failed (use --force to render anyway):\n" + "\n".join(problems))
    return rc, W.build(pr, rc, output_prefix=f"onegpu/{rc.name}")


def cmd_render(a):
    from .comfy import ComfyClient
    from .timing import TimingLog

    if len(a.recipe) > 1 or a.pre_encode or a.free_first:
        return cmd_render_film(a)
    rc, g = _render_graph(a.recipe[0], a.prompt, a.force)
    out_dir = Path(a.out_dir)
    log = TimingLog(out_dir / "timings.jsonl")
    cli = ComfyClient(a.server)
    dest, raw_dest = _render_dests(rc, out_dir)
    with log.stage("render", frames=rc.frames, size=[rc.width, rc.height]) as row:
        res = cli.run(g, dest, timeout_s=a.timeout, raw_dest=raw_dest)
        res["upscaled_in_graph"] = bool(rc.upscale_in_graph)
        row.update(exec_s=res["exec_s"])
    (out_dir / f"{rc.name}_recipe.json").write_text(json.dumps(rc.to_dict(), indent=1))
    print(json.dumps({**res, "timings": log.rows}))


def cmd_render_film(a):
    from . import film
    from .comfy import ComfyClient
    from .timing import TimingLog

    if a.prompt and len(a.recipe) > 1:
        sys.exit("--prompt works with one recipe only; set prompt_file in each recipe")
    out_dir = Path(a.out_dir)
    jobs, recipes = [], []
    for path in a.recipe:
        rc, g = _render_graph(path, a.prompt, a.force)
        if any(rc.name == r.name for r in recipes):
            sys.exit(f"two recipes share the name {rc.name!r}: their outputs would overwrite each other")
        dest, raw_dest = _render_dests(rc, out_dir)
        jobs.append(film.Job(rc.name, g, dest, raw_dest))
        recipes.append(rc)
    log = TimingLog(out_dir / "timings.jsonl")
    with log.stage("render_film", clips=len(jobs), pre_encode=a.pre_encode, free_first=a.free_first) as row:
        res = film.render_all(ComfyClient(a.server), jobs, encode_first=a.pre_encode, free_first=a.free_first, timeout_s=a.timeout)
        row.update(wall_per_clip_s=res["wall_per_clip_s"], exec_s=[c.get("exec_s") for c in res["clips"]],
                   encode_s=[c.get("encode_s") for c in res["clips"]], failed=res["failed"])
    for rc in recipes:
        (out_dir / f"{rc.name}_recipe.json").write_text(json.dumps(rc.to_dict(), indent=1))
    print(json.dumps({**res, "timings": log.rows}))
    sys.exit(1 if res["failed"] else 0)


def _recipe_path(name: str) -> Path:
    p = Path(name)
    if p.exists():
        return p
    for d in (Path(__file__).resolve().parents[2] / "configs", Path.cwd() / "configs"):
        if (d / f"{name}.yaml").exists():
            return d / f"{name}.yaml"
    sys.exit(f"recipe {name!r} not found (a YAML path or a name in configs/)")


def _hook(template: str | None):
    if not template:
        return None
    import shlex
    import subprocess

    def run(path, caption):
        args = [a.format(file=str(path), caption=caption) for a in shlex.split(template)]
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode:
            print(f"on-clip hook failed ({r.returncode}): {r.stderr[-300:]}", file=sys.stderr)
    return run


def cmd_film(a):
    import dataclasses

    from . import clipdir, film
    from .comfy import ComfyClient
    from .gpulock import GPULock, require_idle_queue

    if a.tag and len(a.film_dir) > 1:
        sys.exit("--tag works with one film folder only (several films take their folder names)")
    base = R.load(_recipe_path(a.recipe))
    if a.width or a.height:
        base = dataclasses.replace(base, width=a.width or base.width, height=a.height or base.height)
    on_clip, on_final, failed = _hook(a.on_clip), _hook(a.on_final), []
    for film_dir in a.film_dir:
        tag = a.tag or Path(film_dir).resolve().name

        def render_once(film_dir=film_dir, tag=tag):
            clips = clipdir.select(clipdir.load_film(film_dir), a.clips)
            cli = ComfyClient(a.server)
            with GPULock(Path(a.lock).expanduser(), owner=f"olv film {tag}"):
                require_idle_queue(cli)
                return film.render_chain(cli, clips, base, tag=tag, d2=not a.no_d2, frames=a.frames, input_subfolder=a.input_subfolder,
                                         times_csv=Path(a.times) if a.times else None, phase=a.phase, on_clip=on_clip, timeout_s=a.timeout)
        try:
            res = film.with_attempts(render_once, a.attempts, a.retry_wait, what=f"film {tag}")
            if a.join:
                res["final"] = _join(film_dir, None, tag, on_final)
        except Exception as e:
            failed.append(tag)
            res = {"film": tag, "error": str(e)[:400]}
        print(json.dumps(res))
    if failed:
        sys.exit(f"films not finished: {', '.join(failed)}")


def _join(film_dir, out, tag, on_final) -> dict:
    from . import film

    res = film.join_film(Path(film_dir), Path(out) if out else None, tag=tag)
    if on_final:
        on_final(res["file"], res["caption"])
    return res


def cmd_join(a):
    print(json.dumps(_join(a.film_dir, a.out, a.tag, _hook(a.on_final))))


def cmd_upscale(a):
    from .upscale import upscale

    print(json.dumps(upscale(a.input, a.output, a.model, a.width, a.height, batch=a.batch, quality=a.quality, x264=a.x264)))


def cmd_lint(a):
    pr = Path(a.prompt).read_text()
    problems = P.lint(pr, a.seconds)
    print(json.dumps({"words": len(pr.split()), "spoken_words": sum(len(x.split()) for x in P.spoken_lines(pr)), "problems": problems}))
    sys.exit(1 if problems else 0)


def cmd_wer(a):
    from .qa import wer

    ref = Path(a.reference).read_text() if Path(a.reference).exists() else a.reference
    if a.words:   # word times made elsewhere (e.g. faster-whisper on another machine): [{"w"|"word", "t0"|"start", "t1"|"end"}]
        heard = [wer.Word(x.get("w", x.get("word", "")), float(x.get("t0", x.get("start"))), float(x.get("t1", x.get("end"))), float(x.get("p", 1.0)))
                 for x in json.loads(Path(a.words).read_text())]
    else:
        heard = wer.transcribe(a.audio, model=a.model)
    aliases = dict(x.split("=", 1) for x in (a.alias or []))
    res = wer.score(ref, heard, a.seconds, aliases=aliases)
    res["pass"] = wer.passes(res, a.max_window_wer)
    res["words"] = [{"w": w.text.strip(), "t0": round(w.start, 3), "t1": round(w.end, 3), "p": round(w.prob, 3)} for w in heard]  # olv edit reads these
    print(json.dumps({k: v for k, v in res.items() if k not in ("errors", "words")}))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_audio_gate(a):
    from .qa import audio_gate as AG

    if a.mode == "score":
        script = Path(a.script).read_text() if Path(a.script).exists() else a.script
        res = AG.score(script, a.clip, model=a.model)
        if a.out:
            AG.write(res, a.out)
        print(json.dumps({k: v for k, v in res.items() if k != "transcript"}))
        return
    res = AG.compare(json.loads(Path(a.reference).read_text()), json.loads(Path(a.candidate).read_text()),
                     wer_margin=a.wer_margin, lufs_margin=a.lufs_margin, speech_margin_s=a.speech_margin)
    print(json.dumps(res))
    sys.exit(0 if res["pass"] else 1)


def cmd_plan(a):
    import os

    from . import planner as PL
    from . import profiles

    try:
        prof = profiles.load(a.profile)
        sc = PL.load_script(a.script, clip_seconds=a.clip_seconds, scene_path=a.scene)
        sc.facts += PL.load_facts(a.facts)
    except (FileNotFoundError, ValueError, KeyError) as e:
        sys.exit(f"olv plan: {e}")
    plan = PL.plan(sc, prof, anchor_still=a.anchor_still)
    path = PL.write(plan, a.out)
    if a.llm:
        url, model = os.environ.get("OLV_LLM_URL"), os.environ.get("OLV_LLM_MODEL", "")
        req = PL.llm_review_request(sc, plan["text_pass"])
        (Path(a.out) / "text_review_request.md").write_text(req)
        if url:
            (Path(a.out) / "text_review.md").write_text(PL.llm_review(req, url, model, os.environ.get("OLV_LLM_KEY", "")))
    print(json.dumps({"plan": str(path), **PL.summary(plan)}))
    sys.exit(0 if plan["gates_pass"] or a.no_gate else 1)


def cmd_calibrate(a):
    from . import planner as PL
    from . import profiles

    plan = json.loads(Path(a.plan).read_text())
    name = a.profile or plan.get("film", {}).get("profile") or "talking_head"
    cal = PL.calibrate(plan, a.words_dir, profiles.load(name))
    if a.write_profile and cal.get("clips"):
        Path(a.write_profile).write_text(PL.calibration_profile(cal, Path(name).stem))
        cal["profile_written"] = a.write_profile
    print(json.dumps(cal, indent=1))
    sys.exit(0 if cal.get("clips") else 1)


def cmd_edit(a):
    from . import editor as ED
    from . import profiles

    plan = json.loads(Path(a.plan).read_text()) if a.plan else None
    prof = profiles.load(a.profile or (plan or {}).get("film", {}).get("profile") or "talking_head")
    try:
        qa = ED.edit(a.clips_dir, plan, prof, a.out, dry_run=a.dry_run, require_wer=not a.no_wer, title=a.title or "", subtitle=a.subtitle or "",
                     wer_dir=a.wer_dir, captions=a.captions, normalize_framing=a.normalize_framing)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"olv edit: {e}")
    print(json.dumps(ED.summary(qa)))
    sys.exit(0 if a.dry_run or qa["gates_pass"] else 1)


def cmd_profiles(a):
    from . import profiles

    found = profiles.names()
    if not found:
        sys.exit(f"no profiles in {profiles.PROFILE_DIR}: run from the repo checkout (pip install -e .) or set OLV_PROFILE_DIR")
    for n in found:
        print(f"{n:20s} {profiles.load(n).get('description', '')}")


def cmd_camera(a):
    from .camera import analyze

    print(json.dumps(analyze(a.video, plan=a.plan)))


def cmd_flow_check(a):
    from . import flow

    rows = flow.check(a.run_dir)
    for r in rows:
        print(f"{'PASS' if r['pass'] else 'FAIL'}  step {r['step']:>2}  {r['gate']}  {r['note']}")
    sys.exit(0 if flow.passed(rows) else 1)


SHORT_RECIPE = "configs/shorts/cel_vertical.yaml"


def cmd_short_check(a):
    from . import shorts as SH

    spec, rc = SH.load_spec(a.spec), R.load(a.recipe)
    problems = SH.check_spec(spec)
    if a.out:  # write every prompt and graph for inspection; image names are the file names (no upload, no GPU)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for i in range(len(spec["scenes"])):
            try:
                pr = SH.build_prompt(spec, i)
            except (OSError, KeyError):
                continue
            g = W.build(pr, SH.scene_recipe(rc, spec, i, [p.name for p in SH.scene_images(spec, i)]), output_prefix=f"shorts/{spec['slug']}/scene{i + 1:02d}")
            problems += [f"scene {i + 1}: {e}" for e in W.validate(g)]
            (out / f"scene{i + 1:02d}.txt").write_text(pr + "\n")
            (out / f"scene{i + 1:02d}.graph.json").write_text(json.dumps(g, indent=1))
    secs = [float(s.get("seconds", 0)) for s in spec.get("scenes", [])]
    print(json.dumps({"slug": spec.get("slug"), "scenes": len(secs), "picture_s": sum(secs), "size": f"{rc.width}x{rc.height}",
                      "problems": problems}, indent=1))
    sys.exit(1 if SH.blocking(problems) else 0)


def cmd_short_render(a):
    from . import shorts as SH
    from .comfy import ComfyClient

    spec = SH.load_spec(a.spec)
    problems = SH.blocking(SH.check_spec(spec))
    if problems and not a.force:
        sys.exit("spec check failed (use --force to render anyway):\n" + "\n".join(problems))
    only = {int(x) for x in a.only.split(",") if x} if a.only else None
    times = SH.render_short(spec, R.load(a.recipe), a.out_dir, ComfyClient(a.server), only=only, timeout_s=a.timeout, log=lambda m: print(m, flush=True))
    missing = [i + 1 for i in range(len(spec["scenes"])) if not (Path(a.out_dir) / f"scene{i + 1:02d}.mp4").exists() and (not only or i + 1 in only)]
    print(json.dumps({"times": times, "missing": missing}))
    sys.exit(1 if missing else 0)


def cmd_short_voice(a):
    from . import shorts as SH

    wavs = sorted(Path(a.wav_dir).glob(a.pattern))
    if not wavs:
        sys.exit(f"no {a.pattern} files in {a.wav_dir}")
    print(json.dumps(SH.build_voice(wavs, a.out, gap=a.gap)))


def cmd_short_join(a):
    from . import shorts as SH

    w, h = (int(x) for x in a.size.lower().split("x"))
    print(json.dumps(SH.join_short(SH.load_spec(a.spec), a.clips, a.voice_dir, a.out, size=(w, h), bed=a.bed, captions=a.captions, piece_s=a.piece)))


def cmd_motion(a):
    from . import shorts as SH

    for v in a.videos:
        print(json.dumps(SH.motion(v)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="olv", description="Long one-shot audio-video generation on one GPU")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("graph", help="build the ComfyUI API graph (no GPU)")
    s.add_argument("recipe"); s.add_argument("--prompt"); s.add_argument("--out"); s.set_defaults(fn=cmd_graph)
    s = sub.add_parser("render", help="render one or more recipes through a running ComfyUI (several = queued back to back, DiT resident)")
    s.add_argument("recipe", nargs="+"); s.add_argument("--prompt"); s.add_argument("--out-dir", default="out"); s.add_argument("--server")
    s.add_argument("--timeout", type=float, default=3600); s.add_argument("--force", action="store_true")
    s.add_argument("--pre-encode", action="store_true", help="encode every clip's conditioning first (start ComfyUI with --cache-lru; docs/SPEED.md)")
    s.add_argument("--free-first", action="store_true", help="unload models and free VRAM once before the first clip")
    s.set_defaults(fn=cmd_render)
    s = sub.add_parser("film", help="render film folders clip by clip (clipN/prompt.md, assets/), D2 chaining, one GPU job at a time")
    s.add_argument("film_dir", nargs="+", help="one or more film folders, rendered one after another")
    s.add_argument("--recipe", default="production-fast", help="YAML path or a name in configs/")
    s.add_argument("--clips", help="e.g. 1-3,5 (default: all)"); s.add_argument("--server"); s.add_argument("--tag", help="output name prefix")
    s.add_argument("--no-d2", action="store_true", help="ignore <Video 1> rows (no chaining)")
    s.add_argument("--frames", type=int, help="fixed frame count for every clip (default: from each clip's seconds)")
    s.add_argument("--width", type=int); s.add_argument("--height", type=int)
    s.add_argument("--input-subfolder", default="olv", help="ComfyUI input subfolder for uploaded references")
    s.add_argument("--times", help="CSV to append one row per clip (asset,job,settings,seconds,phase)")
    s.add_argument("--phase", default="production", help="phase column of the times CSV (e.g. test for fixtures)")
    s.add_argument("--on-clip", help="command run after each clip, with {file} and {caption} filled in")
    s.add_argument("--lock", default="~/.cache/onegpu-longvideo/gpu.lock", help="exclusive lock file for the GPU")
    s.add_argument("--attempts", type=int, default=1, help="restart a film after an error up to N times; finished clips are skipped")
    s.add_argument("--retry-wait", type=float, default=20.0, help="seconds between attempts")
    s.add_argument("--join", action="store_true", help="join each finished film into final/<tag>.mp4 (plain concat, crf 17, aac 160k)")
    s.add_argument("--on-final", help="command run after each join, with {file} and {caption} filled in")
    s.add_argument("--timeout", type=float, default=3600); s.set_defaults(fn=cmd_film)
    s = sub.add_parser("join", help="join a rendered film folder into final/<tag>.mp4 (plain concat, crf 17, aac 160k; CPU, needs ffmpeg)")
    s.add_argument("film_dir"); s.add_argument("--out", help="output file (default: <film>/final/<tag>.mp4)"); s.add_argument("--tag")
    s.add_argument("--on-final", help="command run after the join, with {file} and {caption} filled in"); s.set_defaults(fn=cmd_join)
    s = sub.add_parser("upscale", help="streaming x2 upscale (CUDA)")
    s.add_argument("input"); s.add_argument("output"); s.add_argument("model"); s.add_argument("--width", type=int, default=1920)
    s.add_argument("--height", type=int, default=1080); s.add_argument("--batch", type=int, default=8); s.add_argument("--quality", type=int, default=18)
    s.add_argument("--x264", action="store_true"); s.set_defaults(fn=cmd_upscale)
    s = sub.add_parser("lint", help="check a prompt")
    s.add_argument("prompt"); s.add_argument("--seconds", type=float, default=29.96); s.set_defaults(fn=cmd_lint)
    s = sub.add_parser("wer", help="per-window WER of an audio file against the intended lines")
    s.add_argument("audio"); s.add_argument("reference"); s.add_argument("--seconds", type=float, default=29.96)
    s.add_argument("--model", default="large-v3-turbo"); s.add_argument("--max-window-wer", type=float, default=0.03); s.add_argument("--out")
    s.add_argument("--words", help="JSON word times from another ASR run; skips transcription (audio may be '-')")
    s.add_argument("--alias", action="append", help="'heard form=script form' for a name the ASR cannot spell (logged in the output)")
    s.set_defaults(fn=cmd_wer)
    s = sub.add_parser("audio-gate", help="speech gate for speed changes: score a clip, or compare a candidate score with a reference (docs/SPEED.md)")
    gs = s.add_subparsers(dest="mode", required=True)
    g = gs.add_parser("score", help="clip WER vs the script, loudness, speech seconds (CPU; needs the qa extra and ffmpeg)")
    g.add_argument("script", help="script text file (or the text itself)"); g.add_argument("clip"); g.add_argument("--out")
    g.add_argument("--model", default="small"); g.set_defaults(fn=cmd_audio_gate)
    g = gs.add_parser("compare", help="PASS when WER <= ref + margin, |dLUFS| <= margin and |d speech s| <= margin")
    g.add_argument("reference"); g.add_argument("candidate"); g.add_argument("--wer-margin", type=float, default=0.05)
    g.add_argument("--lufs-margin", type=float, default=2.0); g.add_argument("--speech-margin", type=float, default=1.0); g.set_defaults(fn=cmd_audio_gate)
    s = sub.add_parser("camera", help="estimate the camera move and compare with the plan")
    s.add_argument("video"); s.add_argument("--plan", choices=["push", "pull", "arc", "slide", "locked"]); s.set_defaults(fn=cmd_camera)
    s = sub.add_parser("plan", help="whole-film planner (flow steps 1-2): plan.json + one prompt per clip")
    s.add_argument("script", help="script YAML or Markdown segment tables"); s.add_argument("--profile", default="talking_head")
    s.add_argument("--clip-seconds", type=float, help="override every clip length"); s.add_argument("--scene", help="YAML with speaker and scene text")
    s.add_argument("--anchor-still", help="image whose grade is the colour anchor"); s.add_argument("--out", default="plan")
    s.add_argument("--facts", help="fact sheet YAML (production data, article, logs); a contradicted claim fails G2F")
    s.add_argument("--llm", action="store_true", help="write the whole-script review request; send it if OLV_LLM_URL is set")
    s.add_argument("--no-gate", action="store_true", help="exit 0 even when a plan gate fails"); s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("edit", help="studio editor (flow steps 9, 11, 12): cut, colour match, loudness, contact sheet, QA")
    s.add_argument("clips_dir"); s.add_argument("--plan"); s.add_argument("--profile"); s.add_argument("--out", default="edit")
    s.add_argument("--title"); s.add_argument("--subtitle"); s.add_argument("--dry-run", action="store_true")
    s.add_argument("--wer-dir", help="folder with clipN.wer.json files (keeps the clip folders clean)")
    s.add_argument("--captions", dest="captions", action="store_true", default=None, help="burn captions in (default: the profile)")
    s.add_argument("--no-captions", dest="captions", action="store_false", help="do not burn captions in (captions.srt is still written)")
    s.add_argument("--normalize-framing", action="store_true", help="crop each clip to the tightest camera view of its set-up (needs opencv)")
    s.add_argument("--no-wer", action="store_true", help="allow clips without wer.json (G8 then only covers checked clips)"); s.set_defaults(fn=cmd_edit)
    s = sub.add_parser("profiles", help="list scenario profiles"); s.set_defaults(fn=cmd_profiles)
    s = sub.add_parser("bgcheck", help="background consistency of a clip vs a reference clip or image (needs opencv + mediapipe)")
    s.add_argument("video"); s.add_argument("reference"); s.add_argument("--fps", type=float, default=2.0); s.add_argument("--out")
    s.set_defaults(fn=lambda a: __import__("onegpu_longvideo.qa.background", fromlist=["main"]).main(
        [a.video, a.reference, "--fps", str(a.fps)] + (["--out", a.out] if a.out else [])))
    s = sub.add_parser("calibrate", help="measured speaking rate of rendered clips vs the plan; suggests a speech band")
    s.add_argument("plan"); s.add_argument("words_dir", help="folder with clipN.json word times or clipN.wer.json files")
    s.add_argument("--profile"); s.add_argument("--write-profile", help="write a profile YAML (extends the plan's profile) with the suggested band")
    s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("flow-check", help="validate a run folder against the required-flow gates (docs/FLOW.md)")
    s.add_argument("run_dir"); s.set_defaults(fn=cmd_flow_check)
    s = sub.add_parser("short-check", help="vertical Short: check a spec, optionally write every scene prompt and graph (no GPU; docs/SHORTS.md)")
    s.add_argument("spec"); s.add_argument("--recipe", default=SHORT_RECIPE); s.add_argument("--out"); s.set_defaults(fn=cmd_short_check)
    s = sub.add_parser("short-render", help="vertical Short: render every missing scene through a running ComfyUI (resume-safe)")
    s.add_argument("spec"); s.add_argument("--recipe", default=SHORT_RECIPE); s.add_argument("--out-dir", default="out/scenes"); s.add_argument("--server")
    s.add_argument("--only", help="comma-separated scene numbers"); s.add_argument("--timeout", type=float, default=2400)
    s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_short_render)
    s = sub.add_parser("short-voice", help="vertical Short: join one wav per sentence into voice.wav + timing.json")
    s.add_argument("wav_dir"); s.add_argument("--pattern", default="s*.wav"); s.add_argument("--gap", type=float, default=0.12)
    s.add_argument("--out", default="out/voice"); s.set_defaults(fn=cmd_short_voice)
    s = sub.add_parser("short-join", help="vertical Short: join scene clips on the narration clock with reframe cuts, mix, loudness")
    s.add_argument("spec"); s.add_argument("--clips", required=True, help="folder with sceneNN.mp4 (upscaled)"); s.add_argument("--voice-dir", required=True)
    s.add_argument("--out", required=True); s.add_argument("--size", default="1080x1920"); s.add_argument("--bed")
    s.add_argument("--captions", help="ASS file")
    s.add_argument("--piece", type=float, default=3.3, help="seconds between reframe cuts"); s.set_defaults(fn=cmd_short_join)
    s = sub.add_parser("motion", help="camera-removed motion per video (needs opencv)")
    s.add_argument("videos", nargs="+"); s.set_defaults(fn=cmd_motion)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
