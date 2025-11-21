import mujoco
import mujoco.viewer
import time
import numpy as np
from gripper import FrankaGripper

# Load your Franka scene
ASSET_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Vision-Language-Control Robot in Simulation/franka_emika_panda"
FRANKA_SCENE_XML = f"{ASSET_PATH}/scene.xml"
model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
data = mujoco.MjData(model)

gripper = FrankaGripper(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 2.5
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -30
    lookat_position = data.body('link1').xpos
    viewer.cam.lookat = lookat_position
    t0 = time.time()

    while viewer.is_running():
        t = (time.time() - t0) % 6
        
        if t < 3:
            gripper.open()
        else:
            gripper.close()
        
        mujoco.mj_step(model, data)
        viewer.sync()

# Open fully
# gripper.open()
# mujoco.mj_step(model, data)
# print("Opening (meters):", gripper.get_opening(), "Percent open:", gripper.get_percent_open())

# # Close fully
# gripper.close()
# mujoco.mj_step(model, data)
# print("Closing (meters):", gripper.get_opening(), "Percent open:", gripper.get_percent_open())

# # Set raw actuator
# gripper.set(128)  # middle force
# mujoco.mj_step(model, data)
# print("Set raw 128:", gripper.get_opening(), "Percent open:", gripper.get_percent_open())

# # Set by percentage
# gripper.set_percent(0.5)  # 50% open
# mujoco.mj_step(model, data)
# print("Set 50%:", gripper.get_opening(), "Percent open:", gripper.get_percent_open())


# for p in np.linspace(0, 1, 5):
#     gripper.set_percent(p)
#     mujoco.mj_step(model, data)
#     print(f"Percent {p:.2f} → opening {gripper.get_opening():.4f} m")


# with mujoco.viewer.launch_passive(model, data) as viewer:
#     viewer.cam.distance = 1.5
#     viewer.cam.azimuth = 120
#     viewer.cam.elevation = -30
#     viewer.cam.lookat = data.body('link1').xpos
    
#     for p in np.linspace(0, 1, 500):
#         gripper.set_percent(p)
#         mujoco.mj_step(model, data)
#         viewer.sync()
#         time.sleep(0.05)