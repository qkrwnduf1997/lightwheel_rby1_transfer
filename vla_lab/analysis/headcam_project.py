"""Project robot-frame points into the 640x480 front (head) image with crop/head_camera.json."""
import json
from pathlib import Path

import numpy as np

CAM = json.loads((Path(__file__).resolve().parents[1] / "analysis/crop/head_camera.json").read_text())
K = np.array(CAM["K"])
R_BC = np.array(CAM["R_base_cam"])
T_BC = np.array(CAM["t_base_cam"])


def project(p_base):
    """(N, 3) robot-frame points -> (N, 2) pixel (u, v). USD camera: -Z forward, +Y up."""
    pc = (np.asarray(p_base, float) - T_BC) @ R_BC
    z = -pc[:, 2]
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]
    v = K[1, 2] - K[1, 1] * pc[:, 1] / z
    return np.stack([u, v], 1)
