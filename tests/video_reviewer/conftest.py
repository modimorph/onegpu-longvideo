import shutil
import subprocess

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
if not shutil.which("ffmpeg"):
    pytest.skip("ffmpeg not installed", allow_module_level=True)

W, H, FPS = 180, 320, 24


def _frame(t, shot):
    """a structured frame: coloured gradient + a moving square; a different palette per shot"""
    y, x = np.mgrid[0:H, 0:W]
    pal = [(220, 60, 40), (30, 90, 200), (60, 200, 90)][shot]
    f = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        f[..., c] = pal[c] * (0.35 + 0.65 * (((x + t * 30) % W) / W if c != 1 else ((y + t * 20) % H) / H))
    cx = int(10 + (t * 70) % (W - 80))
    cy = int(60 + 40 * np.sin(t * 2.0) + shot * 60)
    f[cy:cy + 60, cx:cx + 60] = (255 - pal[0], 255 - pal[1], 255 - pal[2])
    return np.clip(f, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """12 s, 3 shots (hard cuts at 4.0 s and 8.0 s), the middle shot freezes from 5.5 s to 7.0 s. Generated here, no files needed."""
    p = tmp_path_factory.mktemp("synth") / "synth.mp4"
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-an", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(p)], stdin=subprocess.PIPE)
    frozen = None
    for i in range(12 * FPS):
        t = i / FPS
        shot = int(t // 4)
        if 5.5 <= t < 7.0:
            frozen = frozen if frozen is not None else _frame(t, shot)
            fr = frozen
        else:
            fr = _frame(t, shot)
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return p
