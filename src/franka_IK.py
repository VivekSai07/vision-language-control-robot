import numpy as np
import mujoco
import mujoco.viewer
import time
from scipy.spatial.transform import Rotation as R # Dependency for target generation

# ======================================================================================
#  1. ROBUST IK SOLVER (Our best version from previous steps)
# ======================================================================================
def r2w(rot_matrix):
    el = np.array([[rot_matrix[2,1] - rot_matrix[1,2]], [rot_matrix[0,2] - rot_matrix[2,0]], [rot_matrix[1,0] - rot_matrix[0,1]]])
    norm_el = np.linalg.norm(el)
    if norm_el > 1e-10: w = np.arctan2(norm_el, np.trace(rot_matrix)-1) / norm_el * el
    elif rot_matrix[0,0] > 0 and rot_matrix[1,1] > 0 and rot_matrix[2,2] > 0: w = np.array([[0, 0, 0]]).T
    else: w = np.math.pi/2 * np.array([[rot_matrix[0,0]+1], [rot_matrix[1,1]+1], [rot_matrix[2,2]+1]])
    return w.flatten()

def get_J_body(model, data, body_name, rev_joint_idxs):
    J_p = np.zeros((3, model.nv)); J_R = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, J_p, J_R, data.body(body_name).id)
    return np.vstack([J_p[:, rev_joint_idxs], J_R[:, rev_joint_idxs]])

def trim_scale(x,th):
    x         = np.copy(x)
    x_abs_max = np.abs(x).max()
    if x_abs_max > th:
        x = x*th/x_abs_max
    return x

def solve_IK_for_pose(model, data, p_trgt, R_trgt, body_name, arm_joint_idxs, joint_limits,
                      max_steps=500, tolerance=1e-3, damping=1.0):
    q_initial = data.qpos.copy()
    low_limits, high_limits = joint_limits[0], joint_limits[1]

    for i in range(max_steps):
        p_curr = data.body(body_name).xpos
        R_curr = data.body(body_name).xmat.reshape([3, 3])
        J = get_J_body(model, data, body_name, arm_joint_idxs)
        
        p_err = p_trgt - p_curr
        R_err_mat = np.linalg.solve(R_curr, R_trgt)
        w_err = R_curr @ r2w(R_err_mat)
        err = np.concatenate((p_err, w_err))
        
        if np.linalg.norm(err) < tolerance:
            print(f"IK Converged in {i+1} steps.")
            return data.qpos[arm_joint_idxs].copy()

        eps = 1e-1  
        dq = np.linalg.solve(a=(J.T@J) + eps*np.eye(J.shape[1]), b=J.T@err)
        dq = trim_scale(x=dq, th=5.0*np.pi/180.0)
        
        data.qpos[arm_joint_idxs] += dq
        np.clip(data.qpos[arm_joint_idxs], low_limits, high_limits, out=data.qpos[arm_joint_idxs])
        mujoco.mj_forward(model, data)

    print("IK failed to converge.")
    data.qpos[:] = q_initial
    mujoco.mj_forward(model, data)
    return None

# ======================================================================================
#  2. TRAJECTORY PLANNER (Logic adapted from get_grasp_pose_using_ik.py)
# ======================================================================================
def get_z_rot_mat(z_deg):
    # This helper function creates a rotation matrix for the gripper
    rpy = np.deg2rad([z_deg, 3.0, 180.0])
    return R.from_euler('zyx', rpy).as_matrix()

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

            # --- PD Controller ---
            v_error = -data.qvel[ik_args['arm_joint_idxs']]
            torque = (kp * q_error) + (kd * v_error)
            data.ctrl[:7] = torque

            mujoco.mj_step(model, data)
            viewer.sync()

    print("\nSimulation finished.")