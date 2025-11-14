# FrankaGripper API

A **clean and lightweight Python API** to control the **Franka Emika Panda gripper** in MuJoCo simulations.  
This API works with the tendon-based gripper actuator (`actuator8`) defined in the Panda hand XML.

---

## Features

- Fully **open** or **close** the gripper with a single function call.
- Set gripper using **raw actuator values** (0–255) or **normalized percentage** (0–1).
- Read the **current opening** of the fingers in meters.
- Read the **normalized percent opening** for easy integration with high-level planners.
- Designed for **tendon-based gripper simulation** in MuJoCo.

---

## Installation

Make sure you have MuJoCo installed and available in Python:

```bash
pip install mujoco
```

### Usage
```python
import mujoco
import mujoco.viewer
from gripper import FrankaGripper

# Load your Panda scene
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# Initialize the gripper API
gripper = FrankaGripper(model, data)

# Open the gripper
gripper.open()

# Close the gripper
gripper.close()

# Set gripper using raw actuator value
gripper.set(128)  # 0 → open, 255 → fully closed

# Set gripper by percentage
gripper.set_percent(0.5)  # 50% open

# Read current gripper state
opening_meters = gripper.get_opening()
percent_open = gripper.get_percent_open()
print("Opening (m):", opening_meters)
print("Percent open:", percent_open)
```

### API Reference
| Function             | Description                                        |
| -------------------- | -------------------------------------------------- |
| `open()`             | Fully open the gripper (minimum force).            |
| `close()`            | Fully close the gripper (maximum force).           |
| `set(force)`         | Set raw actuator value (0–255).                    |
| `set_percent(p)`     | Set gripper opening as a percentage (`p` ∈ [0,1]). |
| `get_opening()`      | Returns current finger spread distance in meters.  |
| `get_percent_open()` | Returns normalized opening [0,1].                  |

### Notes
- This API is designed for simulation only and requires the Franka Panda hand XML with tendon actuator setup.
- Fingers are assumed to move symmetrically due to the tendon configuration.
- Ensure MuJoCo mj_step is called after commands to update the simulation state.

### Example Visualization

You can test the gripper in the viewer:
```python
import time
import numpy as np
import mujoco.viewer

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        for p in np.linspace(0, 1, 50):
            gripper.set_percent(p)
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.05)

```

This will smoothly open and close the gripper in the simulation.