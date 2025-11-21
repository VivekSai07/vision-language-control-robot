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
def plan_simple_pick_tasks(model, data, ik_solver_args, pick_pos):
    """
    Plans the simplified trajectory: home -> (open gripper) -> pre-pick -> pick
    """
    print("\n--- Starting Simplified Task Planning ---")
    task_trajectory = []
    grasp_orientation = R.from_euler('zyx', [np.pi, np.pi, 0]).as_matrix()
    approach_height = 0.22
    approach_pick_p = pick_pos + np.array([0, 0, approach_height])
    ready_qpos = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])

    # Task Definitions for the simplified plan
    task_definitions = [
        (None, None, 'open'),                     # Task 0: Go to ready pose AND ensure gripper is open
        (approach_pick_p, grasp_orientation, 'ignore'),  # Task 1: Move to pre-pick
        (pick_pos, grasp_orientation, 'ignore')          # Task 2: Descend to pick
    ]

    # The first task is the ready pose
    task_trajectory.append({'qpos': ready_qpos, 'gripper': task_definitions[0][2]})

    # Start IK solver from the ready pose
    data.qpos[:7] = ready_qpos; mujoco.mj_forward(model, data)

    for i, (p_trgt, R_trgt, gripper_cmd) in enumerate(task_definitions[1:], 1):
        print(f"Solving IK for task {i}...")
        q_solution = solve_IK_for_pose(model, data, p_trgt, R_trgt, **ik_solver_args)
        if q_solution is None: print("Aborting planning."); return None
        task_trajectory.append({'qpos': q_solution, 'gripper': gripper_cmd})

    print("--- Simplified Task Planning Successful ---"); return task_trajectory

# ======================================================================================
#  3. MAIN SCRIPT WITH CORRECTED EXECUTION LOGIC
# ======================================================================================

if __name__ == "__main__":
    # --- Setup ---
    ASSET_PATH = r"C:/Users/Vivek Sai/Downloads/Mujoco/Vision-Language-Control Robot in Simulation/franka_emika_panda"
    FRANKA_SCENE_XML = f"{ASSET_PATH}/scene.xml"
    model = mujoco.MjModel.from_xml_path(FRANKA_SCENE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    home_qpos = data.qpos.copy()

    # --- Initialize APIs ---
    gripper = FrankaGripper(model, data)
    # Note: Using a simple PD controller here as PID object wasn't provided
    pid = FrankaJointPID(
        kp=300.0,       # similar to your PD kp
        ki=5.0,         # NEW – eliminates steady-state error
        kd=20.0,        # similar to your PD kd
        dt=model.opt.timestep
    )
    
    # --- Define Scene and Target ---
    SCENE_OBJECTS = {"red_cube": {"size": 0.02}} # Simplified for this task
    target_object_name = "red_cube"
    
    pick_obj_info = SCENE_OBJECTS[target_object_name]
    pick_center_pos = data.body(target_object_name).xpos.copy()
    target_pick_pos = pick_center_pos + np.array([0, 0, pick_obj_info["size"]])

    # --- Plan Tasks ---
    ik_args = {'body_name': 'hand', 'arm_joint_idxs': np.arange(7), 'joint_limits': model.jnt_range.T[:, :7]}
    task_trajectory = plan_simple_pick_tasks(model, data, ik_args, target_pick_pos)
    if not task_trajectory: raise RuntimeError("Failed to plan trajectory.")

    # --- EXECUTION LOOP ---
    print("\nStarting simulation...")
    data.qpos[:] = home_qpos
    data.qvel[:] = 0
    task_idx = 0
    # Define control modes
    ARM_MOTION = 0
    GRIPPER_ACTION = 1
    current_mode = ARM_MOTION
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 2.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
        lookat_position = data.body('link1').xpos
        viewer.cam.lookat = lookat_position
        # Loop until all tasks are done or the viewer is closed
        while viewer.is_running() and task_idx < len(task_trajectory):
            step_start = time.time()
            
            # Get the current task's targets
            current_task = task_trajectory[task_idx]
            target_arm_qpos = current_task['qpos']

            if current_mode == ARM_MOTION:
                # --- Arm Control ---
                q_curr = data.qpos[ik_args['arm_joint_idxs']]
                qd_curr = data.qvel[ik_args['arm_joint_idxs']]
                arm_torque = pid.compute(target_arm_qpos, q_curr, qd_curr)
                arm_error = target_arm_qpos - q_curr
                data.ctrl[:7] = arm_torque
                data.ctrl[7] = 0

                # Check if arm has reached its target
                if np.linalg.norm(arm_error) < 0.05:
                    print(f"Task {task_idx} [ARM MOTION] complete.")
                    # Switch to gripper mode IF this task has a gripper command
                    if current_task['gripper'] != 'ignore':
                        current_mode = GRIPPER_ACTION
                        print("Switching to GRIPPER ACTION mode.")
                    else:
                        # No gripper action, just move to the next task
                        task_idx += 1

            elif current_mode == GRIPPER_ACTION:
                # --- Gripper Controller is ACTIVE ---
                # Turn OFF arm controller to prevent conflict
                data.ctrl[:7] = 0
                
                # Execute the gripper command
                gripper_cmd = current_task['gripper']
                if gripper_cmd == 'open':
                    target_val = 0
                elif gripper_cmd == 'close':
                    target_val = 255
                
                print(f"Task {task_idx} [GRIPPER ACTION]: Executing '{gripper_cmd}'...")
                
                n_steps = int(0.5 / model.opt.timestep)  # ~0.5 seconds of simulation
                for _ in range(n_steps):
                    data.ctrl[7:] = target_val  # hold command
                    mujoco.mj_step(model, data)
                    viewer.sync()
                
                # Action is complete, move to the next task and switch back to arm mode
                task_idx += 1
                current_mode = ARM_MOTION
                print("Switching back to ARM MOTION mode.")

            
            # --- Simulation and Synchronization ---
            mujoco.mj_step(model, data)
            viewer.sync()
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
        
        # Keep the simulation running for a few seconds after the last task
        if viewer.is_running():
            print("Final task complete. Pausing before exit.")
            time.sleep(5)
            
    print("\nSimulation finished.")