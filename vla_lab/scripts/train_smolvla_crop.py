"""train_smolvla.py with the per-task front-camera crop (Exp A) added to the policy preprocessor.

  python vla_lab/scripts/train_smolvla_crop.py --boxes vla_lab/task_crop_boxes.json --max-vram-gb 7.0 -- <lerobot-train arguments>

lerobot-train loads smolvla_base's saved preprocessor; this inserts TaskCropProcessorStep right
after its device step (images are on the GPU there, before the identity image normalizer), so the
checkpoint's policy_preprocessor.json carries the crop and the boxes for evaluation. Everything else
(VRAM cap, peak report) is train_smolvla.py unchanged.
"""
import argparse
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--boxes", required=True)
a, rest = p.parse_known_args()
sys.argv = [sys.argv[0], *rest]

import lerobot.scripts.lerobot_train as lt  # noqa: E402
from lerobot.processor import DeviceProcessorStep  # noqa: E402

from task_crop import TaskCropProcessorStep, boxes_by_instruction  # noqa: E402

BOXES = boxes_by_instruction(a.boxes)
_make = lt.make_pre_post_processors


def make_with_crop(*args, **kwargs):
    pre, post = _make(*args, **kwargs)
    if not any(isinstance(s, TaskCropProcessorStep) for s in pre.steps):   # resume: already saved
        i = next(k for k, s in enumerate(pre.steps) if isinstance(s, DeviceProcessorStep))
        pre.steps.insert(i + 1, TaskCropProcessorStep(boxes=BOXES))
    print("PREPROCESSOR", [type(s).__name__ for s in pre.steps], flush=True)
    return pre, post


lt.make_pre_post_processors = make_with_crop

# train_smolvla.py parses --max-vram-gb, caps the memory and calls lerobot_train.main(), which now
# resolves make_pre_post_processors to make_with_crop.
import runpy  # noqa: E402
from pathlib import Path  # noqa: E402

runpy.run_path(str(Path(__file__).with_name("train_smolvla.py")), run_name="__main__")
