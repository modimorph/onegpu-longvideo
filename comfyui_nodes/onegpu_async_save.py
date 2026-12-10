"""OLVSaveVideoAsync: the same H.264 MP4 encode as the core SaveVideo, run on its own thread so the next queued prompt starts at once.
It writes <file>.done when the file is complete (ComfyClient.wait_async_save); also registered as SaveVideoAsync, the name the production-fast recipe uses."""
import os
import threading
import time

import folder_paths
from comfy_api.latest import Types


def _encode(video, path):
    t0 = time.perf_counter()
    video.save_to(path + ".part.mp4", format=Types.VideoContainer("mp4"), codec=Types.VideoCodec("h264"))
    os.replace(path + ".part.mp4", path)
    with open(path + ".done", "w") as f:
        f.write(f"{time.perf_counter() - t0:.3f} {time.time():.3f}")


class OLVSaveVideoAsync:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "filename_prefix": ("STRING", {"default": "onegpu/async"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "onegpu"

    def save(self, video, filename_prefix):
        w, h = video.get_dimensions()
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), w, h)
        filename = f"{name}_{counter:05}_.mp4"
        threading.Thread(target=_encode, args=(video, os.path.join(folder, filename)), daemon=False).start()
        return {"ui": {"olv_async_video": [{"filename": filename, "subfolder": subfolder, "type": "output"}],
                       "text": [os.path.join(folder, filename)]}}


NODE_CLASS_MAPPINGS = {"OLVSaveVideoAsync": OLVSaveVideoAsync, "SaveVideoAsync": OLVSaveVideoAsync}
NODE_DISPLAY_NAME_MAPPINGS = {"OLVSaveVideoAsync": "OLV save video (encode on a thread)", "SaveVideoAsync": "Save video (encode on a thread)"}
