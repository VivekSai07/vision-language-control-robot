# Franka PID Controller API

1) A simple, robust joint-space PID controller for the Franka Emika Panda robot.  
2) Designed for MuJoCo simulation but can be used in any control loop.

This module provides:
- Classic PID control (Proportional + Integral + Derivative)
- Anti-windup clamping
- Torque limiting for safety
- Automatic dt estimation
- Clean object-oriented API

---

## 📦 Importing

```python
from control.franka_pid_api import FrankaJointPID
```

### 🚀 Usage Example
```python
import mujoco
import numpy as np

from control.franka_pid_api import FrankaJointPID

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

pid = FrankaJointPID(
    kp=300.0,
    ki=5.0,
    kd=20.0,
    dt=model.opt.timestep
)

q_des = np.array([0, -0.6, 0, -2.0, 0, 1.5, 0.8])

while True:
    q_curr = data.qpos[:7]
    qd_curr = data.qvel[:7]

    torque = pid.compute(q_des, q_curr, qd_curr)
    data.ctrl[:7] = torque

    mujoco.mj_step(model, data)
```

### 🛠️ Features
✔ Full PID Control
- Eliminates steady-state error via integral term.

✔ Anti-Windup
- Integral term is clamped to avoid instability.

✔ Velocity Damping
- Derivative term stabilizes motions and reduces overshoot.

✔ Torque Saturation
- Protects robot and simulation from unrealistic forces.

✔ Clean Drop-in Replacement
- Easily replaces any PD controller in existing code.

### ⚙️ API Reference
`FrankaJointPID(kp, ki, kd, dt, integral_limit, torque_limit)` - Creates a 7-DoF joint PID controller.

`.compute(q_des, q_curr, qd_curr)` - Returns torque command (7,).

`.reset()` - Clears accumulated integral error (use when switching targets).

### 📁 File Structure
```bash
control/
│
├── franka_pid_api.py
└── README.md 
```