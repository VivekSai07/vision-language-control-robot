import mujoco
import mujoco.viewer
import numpy as np
import time
import matplotlib.pyplot as plt
from PIL import Image

# ======================================================================================
#  1. ROBUST OFFSCREEN RENDERER (This is the correct, supported method)
# ======================================================================================
def capture_image_offscreen(model, data, camera_name, width=640, height=480):
    """
    Captures an image from a named camera using the offscreen renderer.
    This is independent of the interactive viewer.
    """
    # Create a renderer instance for this capture
    renderer = mujoco.Renderer(model, height, width)
    
    # The renderer needs to be told where the camera is.
    renderer.update_scene(data, camera=camera_name)
    
    # Render the scene and get the pixels
    pixels = renderer.render()
    
    # IMPORTANT: The renderer should be closed to free up GPU resources.
    renderer.close()
    
    return pixels

# ======================================================================================
#  2. MAIN SIMULATION SCRIPT
# ======================================================================================

# --- Setup ---
ASSET_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Vision-Language-Control Robot in Simulation/franka_emika_panda"
FRANKA_SCENE_XML = f"{ASSET_PATH}/scene.xml"
model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
data = mujoco.MjData(model)

# Sanity check for the perception camera
try:
    model.camera('panda_eye_to_hand')
    print("Successfully found 'panda_eye_to_hand' in the model.")
except KeyError:
    print("\nFATAL ERROR: Camera 'panda_eye_to_hand' not found in XML.")
    print("Please add the <camera> tag to your scene.xml file.\n")
    exit()

# --- Controller Parameters ---
target_qpos = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
kp = 100.0; kd = 20.0

print("Running Simulation. An image will be captured periodically from 'perception_cam'.")

# Initialize matplotlib for live plotting
plt.ion()
fig, ax = plt.subplots()

# Use the standard interactive viewer for visualization
with mujoco.viewer.launch_passive(model, data) as viewer:
    # You can still configure the interactive camera for your own debugging
    viewer.cam.distance = 2.5
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -30
    lookat_position = data.body('link1').xpos
    viewer.cam.lookat = lookat_position

    start_time = time.time()
    while viewer.is_running() and time.time() - start_time < 15:
        step_start = time.time()

        # --- PD control (drives the robot) ---
        position_error = target_qpos - data.qpos[:7]
        velocity_error = -data.qvel[:7]
        torque = (kp * position_error) + (kd * velocity_error)
        data.ctrl[:7] = torque

        mujoco.mj_step(model, data)

        # --- Image Capture Logic ---
        # Capture an image from our named camera periodically
        if int(data.time * 100) % 100 == 0: # ~ every 1 second
            print(f"Capturing image at t={data.time:.2f}s...")
            img = capture_image_offscreen(model, data, camera_name="panda_eye_to_hand", width=480, height=480)
            
            # Display the captured image using matplotlib
            ax.clear()
            ax.imshow(img)
            ax.set_title(f"Perception View @ t={data.time:.2f}s")
            ax.axis("off")
            plt.draw()
            plt.pause(0.01)
            
        # viewer.sync() handles the interactive window
        viewer.sync