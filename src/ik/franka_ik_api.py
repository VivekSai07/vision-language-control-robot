# ============================================================
#   FRANKA IK API — Minimal, Clean, Reusable
# ============================================================

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R


# ------------------------------------------------------------
# 1. Rotation-error helper (Rodrigues-like log(R))
# ------------------------------------------------------------
def r2w(rot_matrix):
    """Convert rotation matrix to axis-angle vector (log map)."""
    el = np.array([
        [rot_matrix[2,1] - rot_matrix[1,2]],
        [rot_matrix[0,2] - rot_matrix[2,0]],
        [rot_matrix[1,0] - rot_matrix[0,1]]
    ])
    norm_el = np.linalg.norm(el)

    if norm_el > 1e-10:
        w = np.arctan2(norm_el, np.trace(rot_matrix) - 1) / norm_el * el
    elif rot_matrix[0,0] > 0 and rot_matrix[1,1] > 0 and rot_matrix[2,2] > 0:
        w = np.array([[0, 0, 0]]).T
    else:
        w = np.pi/2 * np.array([[rot_matrix[0,0]+1],
                                 [rot_matrix[1,1]+1],
                                 [rot_matrix[2,2]+1]])
    return w.flatten()


# ------------------------------------------------------------
# 2. Jacobian extractor for any body
# ------------------------------------------------------------
def get_J_body(model, data, body_name, rev_joint_idxs):
    """Returns 6×N Jacobian for the specified body and joints."""
    Jp = np.zeros((3, model.nv))
    JR = np.zeros((3, model.nv))

    mujoco.mj_jacBody(model, data, Jp, JR, data.body(body_name).id)

    return np.vstack([Jp[:, rev_joint_idxs], JR[:, rev_joint_idxs]])


# ------------------------------------------------------------
# 3. Limit step size (stability)
# ------------------------------------------------------------
def trim_scale(x, th):
    """Scales vector x so its largest element does not exceed threshold."""
    x = np.copy(x)
    m = np.abs(x).max()
    return x * th/m if m > th else x


# ------------------------------------------------------------
# 4. Main IK Solver (position + orientation)
# ------------------------------------------------------------
def solve_IK_for_pose(
    model,
    data,
    p_trgt,
    R_trgt,
    body_name,
    arm_joint_idxs,
    joint_limits,
    max_steps=500,
    tolerance=1e-3,
    damping=1e-1
):
    """
    Compute IK for Franka arm end-effector.

    Args:
        model, data        : MuJoCo model and data
        p_trgt             : target position 3×1
        R_trgt             : target orientation 3×3
        body_name          : name of EE body ("hand")
        arm_joint_idxs     : joint indices (usually np.arange(7))
        joint_limits       : [low, high] joint bounds
        max_steps, tol     : IK iteration params
        damping            : epsilon for DLS inversion

    Returns:
        qpos_solution (7,) or None if fails
    """

    q_initial = data.qpos.copy()
    low_limits, high_limits = joint_limits[0], joint_limits[1]

    for step in range(max_steps):

        # --- Current EE pose ---
        p_curr = data.body(body_name).xpos
        R_curr = data.body(body_name).xmat.reshape(3, 3)

        # --- Errors ---
        p_err = p_trgt - p_curr
        R_err = np.linalg.solve(R_curr, R_trgt)
        w_err = R_curr @ r2w(R_err)

        err = np.concatenate([p_err, w_err])

        # Convergence check
        if np.linalg.norm(err) < tolerance:
            print(f"IK Converged in {step+1} steps.")
            return data.qpos[arm_joint_idxs].copy()

        # --- Jacobian ---
        J = get_J_body(model, data, body_name, arm_joint_idxs)

        # --- Damped Least Squares ---
        H = J.T @ J + damping * np.eye(J.shape[1])
        dq = np.linalg.solve(H, J.T @ err)
        dq = trim_scale(dq, th=np.deg2rad(5))  # limit to 5° per step

        # --- Update joints ---
        data.qpos[arm_joint_idxs] += dq
        np.clip(data.qpos[arm_joint_idxs], low_limits, high_limits,
                out=data.qpos[arm_joint_idxs])

        mujoco.mj_forward(model, data)

    print("IK failed to converge.")
    data.qpos[:] = q_initial
    mujoco.mj_forward(model, data)
    return None
