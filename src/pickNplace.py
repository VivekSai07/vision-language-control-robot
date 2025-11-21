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
ARM_JOINT_IDS = list(range(7))
EE_BODY_NAME = 'hand'

# Franka Panda joint limits (rad) based on common documentation
JOINT_LIMITS = np.array([
    [-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698],
    [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973]
]).T

# Home pose provided by the user
READY_QPOS = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])

# Fixed downward orientation for the end-effector
R_downward = R.from_euler('xyz', [180, 0, 0], degrees=True).as_matrix()

# --- Pick and Place Trajectory Definition ---
# Defines waypoints for a specific task.
def define_pick_and_place_trajectory():
    """
    Defines waypoints for picking up the red cube and placing it on the blue cube.
    Each waypoint is defined as (position, orientation, phase_action)
    where phase_action is 'move', 'grasp', or 'release'.
    """

    # --- Task-specific coordinates ---
    # Red cube position: [0.3, -0.2, 0.285] (center from XML)
    p_red_cube_center = np.array([0.4, -0.2, 0.285])
    red_cube_half_height = 0.02

    # Blue block position: [0.3, 0.2, 0.295] (center from XML)
    p_blue_block_center = np.array([0.4, 0.2, 0.295])
    blue_block_half_height = 0.03

    # Calculate precise Z positions
    z_red_cube_top = p_red_cube_center[2] + red_cube_half_height # 0.305
    z_blue_block_top = p_blue_block_center[2] + blue_block_half_height # 0.325

    # Target Z for grasp: slightly above red cube center, below top surface.
    # We want the gripper fingers to close around the object's body.
    # Let's target the end-effector center at the red cube's center Z.
    p_grasp_target = p_red_cube_center.copy()

    # Calculate placement target for red cube (half-height = 0.02)
    # Target Z = Blue block top Z + Red cube half-height = 0.325 + 0.02 = 0.345
    p_placement_center = np.array([p_blue_block_center[0], p_blue_block_center[1], z_blue_block_top + red_cube_half_height])

    # --- Waypoint definitions ---
    waypoints = [
        # Phase 0: Start Position (Home)
        {'name': 'home', 'pos': np.array([0.4, 0.0, 0.6]), 'action': 'move', 'R': R_downward},

        # Phase 1: Approach Red Cube (high clearance)
        {'name': 'approach_red', 'pos': p_red_cube_center + np.array([0, 0, 0.15]), 'action': 'move', 'R': R_downward},

        # Phase 2: Grasp Red Cube (Pre-grasp)
        # We lower the robot to a position just above the red cube before grasping.
        {'name': 'pre_grasp_red', 'pos': p_red_cube_center + np.array([0, 0, 0.05]), 'action': 'move', 'R': R_downward},

        # Phase 3: Grasp Red Cube (Grasp point)
        # Lower further to grasp point, then close gripper.
        {'name': 'grasp_red_point', 'pos': p_grasp_target, 'action': 'grasp', 'R': R_downward},

        # Phase 4: Lift Red Cube (Lift to clearance height)
        {'name': 'lift_red', 'pos': p_red_cube_center + np.array([0, 0, 0.15]), 'action': 'move', 'R': R_downward},

        # Phase 5: Approach Placement Position (over blue cube)
        {'name': 'approach_blue', 'pos': p_placement_center + np.array([0, 0, 0.15]), 'action': 'move', 'R': R_downward},

        # Phase 6: Place Red Cube (Pre-release)
        # Lower the robot to a position just above the target placement.
        {'name': 'pre_release_blue', 'pos': p_placement_center + np.array([0, 0, 0.05]), 'action': 'move', 'R': R_downward},

        # Phase 7: Place Red Cube (Release point)
        # Lower to final placement point, then open gripper.
        {'name': 'release_blue_point', 'pos': p_placement_center, 'action': 'release', 'R': R_downward},

        # Phase 8: Retract from placement point
        {'name': 'retract', 'pos': p_placement_center + np.array([0, 0, 0.15]), 'action': 'move', 'R': R_downward},

        # Phase 9: Return to home
        {'name': 'return_home', 'pos': np.array([0.4, 0.0, 0.6]), 'action': 'move', 'R': R_downward},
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

    # --- Pick and place trajectory and control variables ---
    trajectory_waypoints = define_pick_and_place_trajectory()
    num_waypoints = len(trajectory_waypoints)
    start_time = time.time()

    current_segment_index = 0
    segment_transition_start_time = time.time()
    segment_duration = 2.0 # seconds to move between waypoints

    # Damping parameter for DLS (from ik_api.py)
    damping = 1e-1
    # Convergence threshold (error norm below this value)
    tolerance = 1e-2

    # --- Gripper state control ---
    # We add a small delay after gripper action to ensure it fully opens/closes.
    action_delay_start = 0.0
    action_delay_duration = 1.0

    # Open viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
        viewer.cam.lookat = data.body('link1').xpos

        print("Starting pick and place trajectory...")

        while viewer.is_running():
            t_sim = time.time() - start_time

            # --- 1. Waypoint Transition Logic ---
            t_elapsed_segment = time.time() - segment_transition_start_time
            t_ratio = min(1.0, t_elapsed_segment / segment_duration)

            # Check if this segment is complete based on time ratio
            if t_ratio == 1.0:
                # Get the action for the waypoint we just reached (current_segment_index)
                completed_waypoint = trajectory_waypoints[current_segment_index]
                action = completed_waypoint['action']

                # Perform actions at specific waypoints
                if action == 'grasp':
                    print(f"[{t_sim:.2f}s] Action: GRASP Red Cube")
                    gripper.close()
                    action_delay_start = time.time() # Start delay timer
                elif action == 'open':
                    print(f"[{t_sim:.2f}s] Action: OPEN Gripper")
                    gripper.open()
                    action_delay_start = time.time() # Start delay timer
                elif action == 'release':
                    print(f"[{t_sim:.2f}s] Action: RELEASE Red Cube")
                    gripper.open()
                    action_delay_start = time.time() # Start delay timer

                # Move to the next waypoint.
                current_segment_index = (current_segment_index + 1) % num_waypoints
                segment_transition_start_time = time.time() # Reset timer for new segment

            # --- 2. Gripper Action Delay ---
            # Hold position for a short time after grasp/release to ensure stability.
            if action_delay_start > 0 and (time.time() - action_delay_start) < action_delay_duration:
                # If a delay is active, freeze position by setting t_ratio back to 0.
                t_ratio = 0.0
            else:
                action_delay_start = 0.0 # Clear delay once duration passed

            # --- 3. Smooth Trajectory Generation (Linear Interpolation) ---
            # Get start and end waypoints for the current segment
            p_start = trajectory_waypoints[current_segment_index]['pos']
            R_start = trajectory_waypoints[current_segment_index]['R']

            # Find next waypoint (wrap around for loop)
            p_end = trajectory_waypoints[(current_segment_index + 1) % num_waypoints]['pos']
            R_end = trajectory_waypoints[(current_segment_index + 1) % num_waypoints]['R']

            # Linear interpolation for position
            p_trgt = p_start + (p_end - p_start) * t_ratio
            R_trgt = R_downward # Constant orientation

            # --- 4. IK Calculation (DLS step towards interpolated target) ---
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

            # --- 5. Simulation Step and Viewer Update ---
            mujoco.mj_step(model, data)
            viewer.sync()