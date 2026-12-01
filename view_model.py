"""Open a robot model in the MuJoCo viewer, no policy, starting in the stand keyframe.

    .venv/bin/python view_model.py            # Asimov (scene_stand.xml)
"""
import sys
from pathlib import Path

import mujoco
import mujoco.viewer

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("scene_stand.xml")).resolve()
m = mujoco.MjModel.from_xml_path(str(path))
d = mujoco.MjData(m)
k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
mujoco.mj_resetDataKeyframe(m, d, max(k, 0))   # pose + motor targets = standing pose
mujoco.mj_forward(m, d)
mujoco.viewer.launch(m, d)
