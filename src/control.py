import mujoco
import mujoco.viewer
import numpy as np
import time
from scipy.spatial.transform import Rotation as R
# Import your provided IK code (assuming ik/franka_ik_api.py is correct path)
from ik.franka_ik_api import r2w, get_J_body, trim_scale 
from gripper.gripper import FrankaGripper # Import the minimal gripper code above

# --- Constants ---

# Franka Panda arm configuration details
ARM_JOINT_NAMES = [
    'panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4',
    'panda_joint5', 'panda_joint6', 'panda_joint7'
]
# Ensure these indices match the arm joints in your model; 
# range(7) assumes they are the first 7 joints in the model definition.
ARM_JOINT_IDS = list(range(7)) 
EE_BODY_NAME = 'hand' # End-effector body name from scene.xml

# Franka Panda joint limits (rad) based on common documentation
JOINT_LIMITS = np.array([
    [-2.8973, 2.8973],
    [-1.7628, 1.7628],
    [-2.8973, 2.8973],
    [-3.0718, -0.0698], # Joint 4 has a narrow range (approx -176 deg to -4 deg)
    [-2.8973, 2.8973],
    [-0.0175, 3.7525], # Joint 6 has a narrow range (approx -1 deg to 215 deg)
    [-2.8973, 2.8973]
]).T # Transpose for low and high limits as separate arrays

# Home pose provided by the user
READY_QPOS = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
R_downward = R.from_euler('xyz', [180, 0, 0], degrees=True).as_matrix()

# --- Trajectory Definition ---
# Define a sequence of target poses (position and orientation) for the end-effector.
def define_waypoints():
    """Defines 5 target poses for the robot's end-effector."""
    waypoints = []

    # 1. Start pose: Above the center of the workspace (close to initial home config)
    p1 = np.array([0.4, 0.0, 0.6])

    # 2. Above Red Cube (from scene.xml: red_cube pos="0.3 -0.2 0.285")
    p2 = np.array([0.3, -0.2, 0.4])

    # 3. Intermediate point between red and blue cubes
    p3 = np.array([0.3, 0.0, 0.4])

    # 4. Above Blue Block (from scene.xml: blue_block pos="0.3 0.2 0.295")
    p4 = np.array([0.3, 0.2, 0.4])

    # 5. Return to start position (Waypoint 1)
    p5 = np.array([0.4, 0.0, 0.6])

    # Define orientation (target rotation matrix) for all waypoints.
    R_downward = R.from_euler('xyz', [180, 0, 0], degrees=True).as_matrix()

    # Create list of (position, orientation) tuples
    waypoints = [
        (p1, R_downward),
        (p2, R_downward),
        (p3, R_downward),
        (p4, R_downward),
        (p5, R_downward),
    ]
    return waypoints


# --- Main Control Script ---
if __name__ == "__main__":
    # Load model and data
    ASSET_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Vision-Language-Control Robot in Simulation/franka_emika_panda"
    FRANKA_SCENE_XML = f"{ASSET_PATH}/scene.xml"
    model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
    data = mujoco.MjData(model)

    # Initialize gripper and set initial robot pose
    gripper = FrankaGripper(model, data)
    data.qpos[ARM_JOINT_IDS] = READY_QPOS
    mujoco.mj_forward(model, data)

    # Initialize waypoints and control variables
    trajectory_waypoints = define_waypoints()
    num_waypoints = len(trajectory_waypoints)
    start_time = time.time()

    # --- New variables for smooth trajectory ---
    current_segment_index = 0
    segment_transition_start_time = time.time()
    segment_duration = 3.0 # seconds to move between waypoints

    # Damping parameter for DLS (from ik_api.py)
    damping = 1e-1
    # Convergence threshold (error norm below this value)
    tolerance = 1e-2

    # Open viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
        viewer.cam.lookat = data.body('link1').xpos

        print("Starting trajectory with smooth interpolation...")

        while viewer.is_running():
            # --- 1. Periodic Gripper Control ---
            t_sim = time.time() - start_time
            if (t_sim % 6) < 3:
                gripper.open()
            else:
                gripper.close()

            # --- 2. Smooth Trajectory Generation (Linear Interpolation) ---
            # Calculate time elapsed since starting this segment
            t_elapsed_segment = time.time() - segment_transition_start_time

            # Calculate interpolation ratio (t_ratio goes from 0 to 1 over segment duration)
            t_ratio = min(1.0, t_elapsed_segment / segment_duration)

            # Get start and end waypoints for the current segment
            # The segment goes from waypoint current_segment_index to waypoint (current_segment_index + 1) % num_waypoints
            p_start, R_start = trajectory_waypoints[current_segment_index]
            p_end, R_end = trajectory_waypoints[(current_segment_index + 1) % num_waypoints]

            # Linear interpolation for position
            p_trgt = p_start + (p_end - p_start) * t_ratio
            # For orientation, we'll just keep it constant for this simple trajectory.
            R_trgt = R_downward 

            # Check if this segment is complete based on time ratio
            if t_ratio == 1.0:
                print(f"[{time.time()-start_time:.2f}s] Completed segment to waypoint {current_segment_index}, starting next segment.")
                current_segment_index = (current_segment_index + 1) % num_waypoints
                segment_transition_start_time = time.time() # Reset timer for new segment

            # --- 3. IK Calculation (DLS step towards interpolated target) ---
            # Get current end-effector pose
            p_curr = data.body(EE_BODY_NAME).xpos
            R_curr = data.body(EE_BODY_NAME).xmat.reshape(3, 3)

            # Calculate position error and orientation error (w_err using r2w)
            p_err = p_trgt - p_curr
            R_err = np.linalg.solve(R_curr, R_trgt)
            w_err = R_curr @ r2w(R_err)

            err = np.concatenate([p_err, w_err])

            # Calculate Jacobian for DLS
            J = get_J_body(model, data, EE_BODY_NAME, ARM_JOINT_IDS)

            # Damped Least Squares update
            H = J.T @ J + damping * np.eye(J.shape[1])
            dq = np.linalg.solve(H, J.T @ err)
            dq = trim_scale(dq, th=np.deg2rad(5))

            # Update joints based on calculated dq
            data.qpos[ARM_JOINT_IDS] += dq

            # Apply joint limits
            np.clip(data.qpos[ARM_JOINT_IDS], JOINT_LIMITS[0], JOINT_LIMITS[1],
                    out=data.qpos[ARM_JOINT_IDS])

            # --- 4. Simulation Step and Viewer Update ---
            mujoco.mj_step(model, data)
            viewer.sync()