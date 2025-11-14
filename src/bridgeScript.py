import mujoco
import mujoco.viewer
import numpy as np
import time
from scipy.spatial.transform import Rotation as R

# ======================================================================================
#  CORE ROBOTICS TOOLS (IK Solver, Trajectory Planner) - Re-used from previous steps
# ======================================================================================

# (Include the robust solve_IK_for_pose, get_J_body, and r2w functions here...)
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

def plan_dynamic_pick_and_place(model, data, ik_solver_args, pick_pos, place_pos):
    print("\n--- Starting Dynamic Trajectory Planning ---")
    joint_trajectory = []
    grasp_orientation = R.from_euler('zyx', [0, np.pi, 0]).as_matrix()
    approach_height = 0.12
    
    approach_pick_p = pick_pos + np.array([0, 0, approach_height])
    approach_place_p = place_pos + np.array([0, 0, approach_height])
    
    # Define a known-good starting pose for the robot
    ready_qpos = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])

    cartesian_waypoints = [
        (approach_pick_p, grasp_orientation), (pick_pos, grasp_orientation),
        (approach_pick_p, grasp_orientation), (approach_place_p, grasp_orientation),
        (place_pos, grasp_orientation), (approach_place_p, grasp_orientation)
    ]
    
    # Start the IK solver from our known "ready" pose
    data.qpos[:7] = ready_qpos
    mujoco.mj_forward(model, data)
    
    # The first waypoint in our plan is always the ready pose
    joint_trajectory.append(ready_qpos)
    
    for p_trgt, R_trgt in cartesian_waypoints:
        print(f"Solving for Cartesian waypoint: {p_trgt.round(3)}...")
        q_solution = solve_IK_for_pose(model, data, p_trgt, R_trgt, **ik_solver_args)
        if q_solution is not None: joint_trajectory.append(q_solution)
        else: print("Aborting planning."); return None

    print("--- Dynamic Trajectory Planning Successful ---"); return joint_trajectory

# ======================================================================================
#  MOCK PERCEPTION MODULE
# ======================================================================================
def get_target_from_text_command(command, scene_objects):
    """
    This is our MOCK VLM. It finds the target object name using simple keywords.
    """
    print(f"\nPerception System: Processing command '{command}'...")
    for obj_name, obj_info in scene_objects.items():
        if any(keyword in text_command for keyword in obj_info["keywords"]):
            print(f"Perception System: Target identified as '{obj_name}'.")
            return obj_name
    print("Perception System: Could not identify a target object.")
    return None

# ======================================================================================
#  MAIN SCRIPT
# ======================================================================================

# --- Setup ---
ASSET_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Vision-Language-Control Robot in Simulation/franka_emika_panda"
FRANKA_SCENE_XML = f"{ASSET_PATH}/scene.xml"
model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
home_qpos = data.qpos.copy()

# --- Define the objects, now including their physical size (half-height) ---
# This is crucial for calculating grasp points.
SCENE_OBJECTS = {
    "red_cube":   {"keywords": ["red cube", "red block"],   "size": 0.02},
    "blue_block": {"keywords": ["blue block", "blue cube"], "size": 0.03}
}

# --- Simulate a user's text command ---
text_command = "pick up the red cube and place it on the blue block"

# --- Step 2 & 3: Parse command and get 3D pose ---
target_object_name = get_target_from_text_command(text_command, SCENE_OBJECTS)
# print(target_object_name)

if target_object_name:
    # --- FIX: Calculate accurate grasp and place positions ---
    
    # 1. Get the pick object's info
    pick_object_info = SCENE_OBJECTS[target_object_name]
    pick_object_center_pos = data.body(target_object_name).xpos.copy()
    
    # Calculate the top surface for grasping
    target_pick_pos = pick_object_center_pos + np.array([0, 0, pick_object_info["size"]])

    # 2. Determine the place location (e.g., on top of the other object)
    place_object_name = "blue_block" if target_object_name == "red_cube" else "red_cube"
    place_object_info = SCENE_OBJECTS[place_object_name]
    place_object_center_pos = data.body(place_object_name).xpos.copy()

    # Calculate the position to place the object: top of the place object + height of the object we are holding
    target_place_pos = (place_object_center_pos + 
                       np.array([0, 0, place_object_info["size"] + pick_object_info["size"]]))

    print(f"Robotics System: Target '{target_object_name}' is at {pick_object_center_pos.round(3)}.")
    print(f"Calculated grasp point (top surface): {target_pick_pos.round(3)}")
    print(f"Calculated place point: {target_place_pos.round(3)}")

    # --- Step 4: Plan and Execute Motion (using your existing plan_dynamic_pick_and_place function) ---
    ik_args = {
        'body_name': 'hand', 'arm_joint_idxs': np.arange(7),
        'joint_limits': model.jnt_range.T[:, :7]
    }
    trajectory_q = plan_dynamic_pick_and_place(model, data, ik_args, target_pick_pos, target_place_pos)
    
    # # Online Control Loop (Unchanged)
    if trajectory_q:
        print("\nStarting simulation...")
        data.qpos[:] = home_qpos
        waypoint_idx, kp, kd = 0, 200.0, 28.3
        current_target_q = trajectory_q[waypoint_idx]
        
        with mujoco.viewer.launch_passive(model, data) as viewer:
          while viewer.is_running():
            step_start = time.time()
            q_error = current_target_q - data.qpos[ik_args['arm_joint_idxs']]
            if np.linalg.norm(q_error) < 0.05:
                waypoint_idx += 1
                if waypoint_idx >= len(trajectory_q): print("Trajectory complete!"); break
                current_target_q = trajectory_q[waypoint_idx]
                print(f"Waypoint reached. Moving to waypoint {waypoint_idx}...")
                time.sleep(1.0) # Pause at each waypoint
            
            v_error = -data.qvel[ik_args['arm_joint_idxs']]
            torque = (kp * q_error) + (kd * v_error)
            data.ctrl[:7] = torque
            mujoco.mj_step(model, data); viewer.sync()
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0: time.sleep(time_until_next_step)
        print("\nSimulation finished.")