"""Per-task front-camera crop boxes.

Points that must stay inside a task's box, all projected into the 640x480 front image
(headcam_project.py):

  events  the gripper TCP (observation.ee_pose, robot frame) at every gripper command change
          (grasp / release, including handle grasps and the end of a pull) in all oracle demos;
          1-99 % range over the demos
  spawn   (--with-spawn) the corners of every target object's spawn envelope (environments/Txx.json
          "randomization": centre range grown by the half footprint, at the object's height).
          Off by default: the 100 demos per task already sample the spawn range, and the full
          envelopes (plus T8's untouched front bowl) inflate the boxes. Always saved for figures.

--mode path instead uses the TCP over the whole interaction window (from WINDOW_S before the
first gripper event to WINDOW_S after the last one); lifting and arm entry spread that wide.

The box covers the points plus MARGIN_PX (gripper body and held object around the TCP), is made
square (512x512 model input without padding or distortion), at least MIN_SIDE, and is
shifted/clipped into the image.

  python vla_lab/analysis/task_crop_boxes.py --out vla_lab/task_crop_boxes.json [--mode events|path] [--with-spawn]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from headcam_project import project  # noqa: E402

ROOT = Path.home() / "datasets/vla_lab"
ENV = Path(__file__).resolve().parents[2] / "environments"
W, H = 640, 480
FPS = 15
WINDOW_S = 1.0
MARGIN_PX = 48
MIN_SIDE = 240
SIDES = {"left": slice(0, 3), "right": slice(7, 10)}
GRIP_COL = {"right": 14, "left": 15}


def square_box(x0, y0, x1, y1):
    side = max(x1 - x0, y1 - y0, MIN_SIDE)
    if side > H:  # taller than the image: keep full height, widen only as needed (stretched later)
        w = min(max(x1 - x0, H), W)
        cx = (x0 + x1) / 2
        x0 = int(np.clip(cx - w / 2, 0, W - w))
        return [x0, 0, x0 + int(w), H]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx = int(np.clip(cx - side / 2, 0, W - side))
    by = int(np.clip(cy - side / 2, 0, H - side))
    return [bx, by, bx + int(side), by + int(side)]


def spawn_points(task):
    """Projected corners of the target objects' spawn envelopes (all objects for the legacy T1 spec)."""
    meta = json.loads((ENV / f"T{int(task[1:]):02d}.json").read_text())
    spec = meta.get("randomization") or {"objects": {}}
    objs = {o["name"]: o for o in meta["objects"]}
    legacy = "min_center_distance_m" in spec
    c, s = np.cos(meta["robot_yaw_rad"]), np.sin(meta["robot_yaw_rad"])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    base = np.asarray(meta["robot_base_world"], float)
    pts = []
    for name, r in spec["objects"].items():
        if "follow" in r or not (r.get("target") or legacy):
            continue
        o = objs[name]
        lo, hi = np.array(o["aabb"][0]), np.array(o["aabb"][1])
        half = float(np.max(hi[:2] - lo[:2]) / 2)
        z = (R.T @ (np.asarray(o["center"], float) - base))[2]
        for zz in (lo[2] - base[2], hi[2] - base[2], z):   # bottom, top and centre of the object
            pts += [[x, y, zz] for x in (r["x"][0] - half, r["x"][1] + half) for y in (r["y"][0] - half, r["y"][1] + half)]
    return project(np.array(pts)) if pts else np.zeros((0, 2))


def tcp_points(task, mode):
    root = ROOT / task / "oracle"
    hist = json.loads((root / "meta/keyboard_episodes.json").read_text())
    data = pd.read_parquet(root / "data", columns=["episode_index", "frame_index", "action"])
    uv = []
    for e in hist:
        df = data[data.episode_index == e["episode_index"]].sort_values("frame_index")
        act = np.stack(df["action"])
        ee = np.load(Path(e["raw_directory"]) / "trajectory.npz")["observation.ee_pose"]
        assert len(ee) == len(act), (task, e["episode_index"])
        for side, sl in SIDES.items():
            ev = np.nonzero(np.diff(act[:, GRIP_COL[side]]) != 0)[0] + 1
            if len(ev) == 0:
                continue
            if mode == "events":
                uv.append(project(ee[ev, sl]))
            else:
                lo = max(0, ev[0] - int(WINDOW_S * FPS))
                hi = min(len(ee), ev[-1] + int(WINDOW_S * FPS) + 1)
                uv.append(project(ee[lo:hi, sl]))
    return np.concatenate(uv)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["events", "path"], default="events")
    p.add_argument("--with-spawn", action="store_true")
    a = p.parse_args()
    boxes, points = {}, {}
    for i in range(1, 11):
        t = f"T{i}"
        tcp = tcp_points(t, a.mode)
        (x0, y0), (x1, y1) = np.percentile(tcp, 1, axis=0), np.percentile(tcp, 99, axis=0)
        sp = spawn_points(t)
        if a.with_spawn and len(sp):
            x0, y0 = min(x0, sp[:, 0].min()), min(y0, sp[:, 1].min())
            x1, y1 = max(x1, sp[:, 0].max()), max(y1, sp[:, 1].max())
        raw = [x0 - MARGIN_PX, y0 - MARGIN_PX, x1 + MARGIN_PX, y1 + MARGIN_PX]
        box = square_box(*raw)
        boxes[t] = box
        points[t] = {"tcp": tcp[:: max(1, len(tcp) // 3000)].round(1).tolist(), "spawn": sp.round(1).tolist()}
        print(f"{t}: tcp points {len(tcp)}  raw {np.round(raw).astype(int).tolist()}  box {box}  "
              f"zoom vs baseline {min(512 / (box[2] - box[0]), 512 / (box[3] - box[1])) / 0.8:.2f}x", flush=True)
    a.out.write_text(json.dumps({"boxes_xyxy": boxes, "image_size": [W, H], "mode": a.mode, "with_spawn": a.with_spawn, "margin_px": MARGIN_PX,
                                 "window_s": WINDOW_S, "min_side": MIN_SIDE}, indent=2))
    (a.out.parent / "task_crop_points.json").write_text(json.dumps(points))


if __name__ == "__main__":
    main()
