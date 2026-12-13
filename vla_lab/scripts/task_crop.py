"""Per-task crop of the front (head) camera, as a LeRobot policy preprocessor step (Exp A).

The step looks up the episode's language instruction, crops that task's fixed box out of the
640x480 front image and resizes it to 512x512 (SmolVLA's resize_with_pad is then a no-op, so no
padding is wasted). The wrist cameras are untouched. Boxes come from vla_lab/analysis/task_crop_boxes.py
(grasp / release TCP positions of the oracle demos projected into the head camera).

The step is not in LeRobot's registry, so a saved pipeline records it by class path
("task_crop.TaskCropProcessorStep") and the boxes in its config: a checkpoint trained with it
re-applies the same crop wherever this module is importable (vla_lab/scripts is on PYTHONPATH in
eval_smolvla.sh and run_python.sh).
"""
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor import ObservationProcessorStep
from lerobot.processor.core import TransitionKey

ROOT = Path(__file__).resolve().parents[2]


def boxes_by_instruction(boxes_json):
    """{"T1": [x0, y0, x1, y1], ...} (task_crop_boxes.json) -> {instruction: box} via selected_tasks.csv."""
    boxes = json.loads(Path(boxes_json).read_text())["boxes_xyxy"]
    rows = csv.DictReader(open(ROOT / "selected_tasks.csv", encoding="utf-8-sig"))
    return {r["Language Instruction"].strip(): [int(v) for v in boxes[r["Task"]]] for r in rows if r["Task"] in boxes}


@dataclass
class TaskCropProcessorStep(ObservationProcessorStep):
    """Crop `image_key` to the box of the batch's task instruction(s) and resize to `size` (H, W)."""

    boxes: dict[str, list[int]] = field(default_factory=dict)   # instruction -> [x0, y0, x1, y1] (pixels)
    image_key: str = "observation.images.camera1"
    size: list[int] = field(default_factory=lambda: [512, 512])

    def observation(self, observation):
        if self.image_key not in observation:   # never skip silently: an uncropped run would look like Exp A
            raise KeyError(f"TaskCropProcessorStep: {self.image_key} not in observation {list(observation)}")
        tasks = (self.transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}).get("task")
        img = observation[self.image_key]
        squeeze = img.ndim == 3
        if squeeze:
            img = img[None]
        if isinstance(tasks, str):
            tasks = [tasks]
        if tasks is None or len(tasks) != img.shape[0]:
            raise ValueError(f"TaskCropProcessorStep needs one task per image, got {tasks!r} for {img.shape[0]} images")
        out = []
        for im, task in zip(img, tasks):
            key = task.strip()
            if key not in self.boxes:
                raise KeyError(f"no crop box for task {key!r}")
            x0, y0, x1, y1 = self.boxes[key]
            crop = im[:, y0:y1, x0:x1][None].float()
            out.append(F.interpolate(crop, size=tuple(self.size), mode="bilinear", align_corners=False)[0])
        out = torch.stack(out).to(img.dtype)
        observation = dict(observation)
        observation[self.image_key] = out[0] if squeeze else out
        return observation

    def get_config(self) -> dict[str, Any]:
        return {"boxes": self.boxes, "image_key": self.image_key, "size": list(self.size)}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        obs = dict(features.get(PipelineFeatureType.OBSERVATION, {}))
        if self.image_key in obs:
            obs[self.image_key] = PolicyFeature(type=obs[self.image_key].type, shape=(3, *self.size))
        return {**features, PipelineFeatureType.OBSERVATION: obs}
