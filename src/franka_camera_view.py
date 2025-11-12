import mujoco
import mujoco.viewer
import numpy as np
import time
import matplotlib.pyplot as plt
from PIL import Image

# ======================================================================================
#  CAMERA HELPER
# ======================================================================================
def get_camera_image(model, data, camera_name="camera0", width=640, height=480):
    """
    Captures an RGB image from a named camera in the MuJoCo scene.
    Returns a numpy array (H, W, 3).
    """
    renderer = mujoco.Renderer(model, width, height)
    renderer.update_scene(data, camera=camera_name)
    rgb = renderer.render()
    renderer.close()
    return rgb


# ======================================================================================
#  MAIN SIMULATION
# ======================================================================================
MENAGERIE_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Development"
FRANKA_SCENE_XML = f"{MENAGERIE_PATH}/franka_emika_panda/scene.xml"

model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
data = mujoco.MjData(model)

# --- Controller Parameters ---
target_qpos = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
kp = 100.0
kd = 20.0

print("Running Simulation with Custom Camera View")

# ======================================================================================
#  VIEWER + CAMERA SETUP
# ======================================================================================
with mujoco.viewer.launch_passive(model, data) as viewer:

    # ----- Configure the interactive viewer camera -----
    viewer.cam.distance = 2.5
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -30
    viewer.cam.lookat = data.body('link1').xpos

    start_time = time.time()
    while viewer.is_running() and time.time() - start_time < 10:
        step_start = time.time()

        # ----- PD control -----
        position_error = target_qpos - data.qpos[:7]
        velocity_error = np.zeros(7) - data.qvel[:7]
        torque = (kp * position_error) + (kd * velocity_error)
        data.ctrl[:7] = torque

        mujoco.mj_step(model, data)
        viewer.sync()

        # ======================================================================================
        #  NEW: CAPTURE CAMERA IMAGE EVERY 0.5 SECONDS
        # ======================================================================================
        if int(data.time * 100) % 50 == 0:  # ~ every 0.5s
            img = get_camera_image(model, data, width=480, height=360)
            plt.clf()
            plt.imshow(img)
            plt.axis("off")
            plt.title(f"Camera0 view @ t={data.time:.2f}s")
            plt.pause(0.001)

        # maintain real-time simulation
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

print("Simulation finished.")

# ======================================================================================
#  OPTIONAL: SAVE FINAL CAMERA FRAME
# ======================================================================================
img = get_camera_image(model, data)
# Image.fromarray(img).save("final_camera_frame.png")
# print("Saved final frame to 'final_camera_frame.png'")
