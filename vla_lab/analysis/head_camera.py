"""Front (head) camera model in the robot base frame, read from a task USD (no simulation).

Prints and saves K (640x480) and the robot->camera transform. The head and torso are fixed joints,
so the camera is static in the robot frame and the same for every task.

  ./run_python.sh vla_lab/analysis/head_camera.py --out vla_lab/analysis/crop/head_camera.json
"""
import argparse
import json
from pathlib import Path

import project_paths as paths
paths.prepare_assets()
import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
from pxr import Usd, UsdGeom  # noqa: E402  (only importable once the app exists)

p = argparse.ArgumentParser()
p.add_argument("--task", type=int, default=1)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
ROOT = Path(str(paths.ROOT))
meta = json.loads((ROOT / f"environments/T{a.task:02d}.json").read_text())
stage = Usd.Stage.Open(str(ROOT / meta["usd"]))
cam_prim = stage.GetPrimAtPath("/World/Robot/link_head_2/first_person_camera")
cam = UsdGeom.Camera(cam_prim)
M = np.array(UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T  # column-vector form
# USD camera looks down -Z with +Y up; scale out any prim scale
R_wc = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
t_wc = M[:3, 3]
c, s = np.cos(meta["robot_yaw_rad"]), np.sin(meta["robot_yaw_rad"])
R_wb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
t_wb = np.asarray(meta["robot_base_world"], float)
R_bc = R_wb.T @ R_wc
t_bc = R_wb.T @ (t_wc - t_wb)
f = cam.GetFocalLengthAttr().Get()
ha = cam.GetHorizontalApertureAttr().Get()
W, H = 640, 480
fx = f / ha * W
K = [[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]]
res = {"K": K, "R_base_cam": R_bc.tolist(), "t_base_cam": t_bc.tolist(), "focal_mm": f, "h_aperture_mm": ha,
       "v_aperture_mm": cam.GetVerticalApertureAttr().Get()}
a.out.write_text(json.dumps(res, indent=2))
print("HEADCAM", json.dumps(res))
app.close()
