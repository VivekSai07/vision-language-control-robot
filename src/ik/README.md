# Franka IK API

A clean and reusable Inverse Kinematics (IK) solver for the Franka Emika Panda robot in MuJoCo.

This module provides:
- A numerically stable IK solver  
- Full 6D pose control (position + orientation)  
- Damped least squares (DLS) regularization  
- Joint limit enforcement  
- Reusable functions (Jacobian extraction, rotation log-map, etc.)  

---

## 📦 Importing

```python
from ik.franka_ik_api import solve_IK_for_pose
```

### 🚀 Usage Example
```python
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco

from ik.franka_ik_api import solve_IK_for_pose

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# IK setup
ik_args = {
    "body_name": "hand",
    "arm_joint_idxs": np.arange(7),
    "joint_limits": model.jnt_range.T[:, :7]
}

# Target pose
p_target = np.array([0.5, 0.2, 0.3])
R_target = R.from_euler("xyz", [0, 180, 0], degrees=True).as_matrix()

# Solve IK
q_solution = solve_IK_for_pose(
    model=model,
    data=data,
    p_trgt=p_target,
    R_trgt=R_target,
    **ik_args
)

print("IK Solution qpos:", q_solution)
```

### 🛠️ Features
✔ Damped-Least-Squares IK
- Improves stability near singularities.

✔ Full 6D Cartesian IK
- Tracks position and orientation simultaneously.

✔ Joint Limit Enforcement
- Outputs always remain inside model-defined bounds.

✔ Reusable Helper Functions
- `r2w()` – converts rotation matrix error → axis-angle
- `get_J_body()` – extracts 6×N Jacobian
- `trim_scale()` – step-size limiter for stable IK

### 📁 File Structure
```bash
ik/
│
├── franka_ik_api.py
└── README.md
```