"""Narrator for a Short: one wav per narration sentence, in spec order (input for `olv short-voice`).

    python tools/shorts/narrate_voxcpm.py configs/shorts/examples/dancing-plague.yaml out/dancing-plague/tts

Uses VoxCPM (pip install voxcpm; accept the model licence yourself). The narrator voice is designed once from a text description,
then cloned for every sentence with a fixed seed, so all sentences share one voice. GPU, small; never run it while a video renders.
Our measured narrator read at 171-197 words per minute over voiced time, faster than the 160 wpm plan; slow the text with commas if needed.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

ap = argparse.ArgumentParser()
ap.add_argument("spec"); ap.add_argument("out")
ap.add_argument("--model", default="openbmb/VoxCPM2")
ap.add_argument("--voice", default="A middle-aged man, deep, warm, serious documentary narrator voice, "
                                    "steady storytelling pace, slightly dramatic, General American")
ap.add_argument("--style", default="clear documentary narration, steady, dramatic")
ap.add_argument("--seed", type=int, default=4242)
a = ap.parse_args()

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from voxcpm import VoxCPM  # noqa: E402

from onegpu_longvideo.shorts import load_spec  # noqa: E402

sents = [s for sc in load_spec(a.spec)["scenes"] for s in sc["narration"]]
os.makedirs(a.out, exist_ok=True)
m = VoxCPM.from_pretrained(a.model)
sr = m.tts_model.sample_rate
ref = os.path.join(a.out, "_ref.wav")
torch.manual_seed(a.seed)
sf.write(ref, m.generate(text=f"({a.voice})This is a story that history almost forgot, and it is completely true.", cfg_value=2.0, inference_timesteps=10), sr)
for i, t in enumerate(sents, 1):
    torch.manual_seed(a.seed + 1000 + i)
    sf.write(os.path.join(a.out, f"s{i:02d}.wav"), m.generate(text=f"({a.style}){t}", reference_wav_path=ref, cfg_value=2.0, inference_timesteps=10), sr)
    print("sentence", i, "of", len(sents), flush=True)
