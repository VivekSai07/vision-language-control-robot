import numpy as np
import mujoco
import mujoco.viewer
import time
from scipy.spatial.transform import Rotation as R # Dependency for target generation
from ik.franka_ik_api import solve_IK_for_pose
from control.franka_pid_api import FrankaJointPID

# ======================================================================================
#  2. TRAJECTORY PLANNER (Logic adapted from get_grasp_pose_using_ik.py)
# ======================================================================================
def plan_pick_and_place_trajectory(model, data, ik_solver_args):
    print("\n--- Starting Hybrid Trajectory Planning ---")
    joint_trajectory = []

    # --- Stage 1: Define a known, "natural" starting pose in JOINT space ---
    ready_qpos = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
    joint_trajectory.append(ready_qpos)

    # --- Stage 2: Plan the rest of the trajectory in CARTESIAN space ---
    # First, find the Cartesian pose of our "ready" position.
    temp_data = mujoco.MjData(model)
    temp_data.qpos[:7] = ready_qpos
    mujoco.mj_forward(model, temp_data)
    start_p = temp_data.body('hand').xpos.copy()
    start_R = temp_data.body('hand').xmat.copy().reshape(3,3)
    
    # Define subsequent waypoints relative to this natural starting pose
    pick_p = start_p - np.array([0.0, 0.0, 0.15]) # Move straight down
    
    pre_place_p = start_p + np.array([-0.1, 0.3, 0.1]) # Move to a place area
    place_p = pre_place_p - np.array([0.0, 0.0, 0.17]) # Move down to place

    cartesian_waypoints = [
        (pick_p, start_R),          # 1. Move down to pick
        (start_p, start_R),         # 2. Move up after picking
        (pre_place_p, start_R),     # 3. Move to pre-place location
        (place_p, start_R),         # 4. Move down to place
        (pre_place_p, start_R),     # 5. Move up after placing
    ]
    
    # Set the IK solver to start from our known "ready" pose
    data.qpos[:7] = ready_qpos
    mujoco.mj_forward(model, data)
    
    for p_trgt, R_trgt in cartesian_waypoints:
        print(f"Solving for Cartesian waypoint: {p_trgt.round(3)}...")
        q_solution = solve_IK_for_pose(model, data, p_trgt, R_trgt, **ik_solver_args)
        if q_solution is not None: joint_trajectory.append(q_solution)
        else: print("Aborting planning."); return None

    print("--- Trajectory Planning Successful ---"); return joint_trajectory


# ======================================================================================
#  3. MAIN SCRIPT
# ======================================================================================

# --- Setup ---
ASSET_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Vision-Language-Control Robot in Simulation/franka_emika_panda"
FRANKA_SCENE_XML = f"{ASSET_PATH}/scene.xml"
model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
data = mujoco.MjData(model)

pid = FrankaJointPID(
    kp=300.0,       # similar to your PD kp
    ki=5.0,         # NEW – eliminates steady-state error
    kd=20.0,        # similar to your PD kd
    dt=model.opt.timestep
)
# --- Offline Planning Stage ---
# Prepare arguments for the IK solver
ik_args = {
    'body_name': 'hand',
    'arm_joint_idxs': np.arange(7),
    'joint_limits': model.jnt_range.T[:, :7]
}
trajectory_q = plan_pick_and_place_trajectory(model, data, ik_args)

# --- Online Control Stage ---
if trajectory_q:
    print("\nStarting simulation. The robot will now execute the planned trajectory.")
    
    # Reset robot to home position before starting
    home_qpos = data.qpos.copy()
    mujoco.mj_resetData(model, data)
    data.qpos[:] = home_qpos
    
    # Controller and simulation parameters
    kp, kd = 200.0, 28.3
    target_idx = 0
    goal_reached_threshold = 0.05 # Radians

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
        lookat_position = data.body('link1').xpos
        viewer.cam.lookat = lookat_position
        start_time = time.time()
        while viewer.is_running() and time.time() - start_time < 30: # 30s timeout
            
            # Check if trajectory is complete
            if target_idx >= len(trajectory_q):
                print("Trajectory complete!")
                break
            
            current_target_q = trajectory_q[target_idx]
            
            # --- Check if the current waypoint is reached ---
            q_error = current_target_q - data.qpos[ik_args['arm_joint_idxs']]
            if np.linalg.norm(q_error) < goal_reached_threshold:
                print(f"Waypoint {target_idx} reached. Moving to next...")
                target_idx += 1
                # Add a small pause at each waypoint
                time.sleep(0.5)
                continue

            # --- PID Controller ---
            q_curr = data.qpos[ik_args['arm_joint_idxs']]
            qd_curr = data.qvel[ik_args['arm_joint_idxs']]

            torque = pid.compute(current_target_q, q_curr, qd_curr)
            data.ctrl[:7] = torque

            mujoco.mj_step(model, data)
            viewer.sync()

    print("\nSimulation finished.")