import mujoco
import mujoco.viewer
import numpy as np
import time
from scipy.spatial.transform import Rotation as R
from gripper.gripper import FrankaGripper
from ik.franka_ik_api import solve_IK_for_pose
from control.franka_pid_api import FrankaJointPID

# ======================================================================================
#  UPGRADED TASK PLANNER (Now includes gripper state)
# ======================================================================================
def plan_pick_and_place_tasks(model, data, ik_solver_args, pick_pos, place_pos):
    print("\n--- Starting Task-Based Trajectory Planning ---")
    task_trajectory = []
    grasp_orientation = R.from_euler('zyx', [0, np.pi, 0]).as_matrix()
    approach_height = 0.12
    
    approach_pick_p = pick_pos + np.array([0, 0, approach_height])
    approach_place_p = place_pos + np.array([0, 0, approach_height])
    ready_qpos = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
    
    data.qpos[:7] = ready_qpos; mujoco.mj_forward(model, data)
    
    # Task Definitions: Each tuple is (target_position, target_orientation, gripper_command)
    task_definitions = [
        (None, None, 'ignore'),  # Task 0: Go to ready pose
        (approach_pick_p, grasp_orientation, 'open'),    # Task 1: Approach pick
        (pick_pos, grasp_orientation, 'ignore'),         # Task 2: Descend to pick
        (pick_pos, grasp_orientation, 'close'),          # Task 3: Grasp
        (approach_pick_p, grasp_orientation, 'ignore'),  # Task 4: Lift
        (approach_place_p, grasp_orientation, 'ignore'), # Task 5: Move to place approach
        (place_pos, grasp_orientation, 'ignore'),        # Task 6: Descend to place
        (place_pos, grasp_orientation, 'open'),          # Task 7: Release
        (approach_place_p, grasp_orientation, 'ignore')  # Task 8: Retreat
    ]

    # The first task is always the ready pose
    task_trajectory.append({'qpos': ready_qpos, 'gripper': task_definitions[0][2]})

    for i, (p_trgt, R_trgt, gripper_cmd) in enumerate(task_definitions[1:], 1):
        print(f"Solving for Task {i}...")
        q_solution = solve_IK_for_pose(model, data, p_trgt, R_trgt, **ik_solver_args)
        if q_solution is None: print("Aborting planning."); return None
        task_trajectory.append({'qpos': q_solution, 'gripper': gripper_cmd})

    print("--- Task Planning Successful ---"); return task_trajectory


# ======================================================================================
#  MAIN SCRIPT WITH UPGRADED TASK EXECUTOR
# ======================================================================================

# --- Setup ---
ASSET_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Vision-Language-Control Robot in Simulation/franka_emika_panda"
FRANKA_SCENE_XML = f"{ASSET_PATH}/scene.xml"
model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
home_qpos = data.qpos.copy()

# --- Initialize Gripper API ---
gripper = FrankaGripper(model, data)
pid = FrankaJointPID(
    kp=400.0,   # similar to your PD gains
    ki=8.0,     # helps eliminate steady-state error
    kd=40.0,
    dt=model.opt.timestep
)

# --- Define Scene Objects ---
SCENE_OBJECTS = {
    "red_cube":   {"keywords": ["red cube", "red block"],   "size": 0.02},
    "blue_block": {"keywords": ["blue block", "blue cube"], "size": 0.03}
}

# --- Simulate Perception ---
text_command = "pick up the red cube and place it on the blue block"
target_object_name = None
for obj_name, obj_info in SCENE_OBJECTS.items():
    if any(keyword in text_command for keyword in obj_info["keywords"]):
        target_object_name = obj_name; break

if target_object_name:
    # --- Calculate grasp and place positions ---
    pick_obj_info = SCENE_OBJECTS[target_object_name]
    pick_center_pos = data.body(target_object_name).xpos.copy()
    target_pick_pos = pick_center_pos + np.array([0, 0, pick_obj_info["size"]])
    
    place_obj_name = "blue_block" if target_object_name == "red_cube" else "red_cube"
    place_obj_info = SCENE_OBJECTS[place_obj_name]
    place_center_pos = data.body(place_obj_name).xpos.copy()
    target_place_pos = place_center_pos + np.array([0, 0, place_obj_info["size"] + pick_obj_info["size"]])

    # --- Plan Task Trajectory ---
    ik_args = {'body_name': 'hand', 'arm_joint_idxs': np.arange(7), 'joint_limits': model.jnt_range.T[:, :7]}
    task_trajectory = plan_pick_and_place_tasks(model, data, ik_args, target_pick_pos, target_place_pos)
    
    # --- Online Control Loop / Task Executor ---
    if task_trajectory:
        print("\nStarting simulation...")
        data.qpos[:] = home_qpos; data.qvel[:] = 0
        
        task_idx = 0
        arm_kp, arm_kd = 400.0, 40.0

        with mujoco.viewer.launch_passive(model, data) as viewer:
          while viewer.is_running():
            step_start = time.time()
            
            # Get the current task
            current_task = task_trajectory[task_idx]
            target_arm_qpos = current_task['qpos']
            
            # --- State Machine to advance tasks ---
            arm_error = target_arm_qpos - data.qpos[ik_args['arm_joint_idxs']]
            if np.linalg.norm(arm_error) < 0.05:
                # Arm has reached its target, execute the gripper command for this task
                gripper_cmd = current_task['gripper']
                
                if gripper_cmd == 'open':
                    gripper.open()
                    print(f"Task {task_idx}: Gripper Opening")
                    time.sleep(1.0) # Wait for action to complete
                elif gripper_cmd == 'close':
                    gripper.close()
                    print(f"Task {task_idx}: Gripper Closing")
                    time.sleep(1.0) # Wait for action to complete
                
                # Advance to the next task
                task_idx += 1
                if task_idx >= len(task_trajectory): print("Trajectory complete!"); break
                print(f"Moving to Task {task_idx}...")
            
            # --- Low-level Arm Controller (PID) ---
            q_curr = data.qpos[ik_args['arm_joint_idxs']]
            qd_curr = data.qvel[ik_args['arm_joint_idxs']]

            arm_torque = pid.compute(target_arm_qpos, q_curr, qd_curr)
            data.ctrl[:7] = arm_torque


            mujoco.mj_step(model, data); viewer.sync()
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0: time.sleep(time_until_next_step)
        print("\nSimulation finished.")