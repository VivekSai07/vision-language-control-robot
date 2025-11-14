# ============================================================
#   FRANKA PID CONTROLLER API — Clean, Reusable, Import Anywhere
# ============================================================

import numpy as np
import time


class FrankaJointPID:
    """
    Clean PID controller for Franka joint-space tracking.
    - Handles 7 DoF vectors
    - Includes integral term (fixes steady-state error)
    - Includes derivative term (velocity damping)
    - Anti-windup included
    """

    def __init__(
        self,
        kp=300.0,
        ki=5.0,
        kd=20.0,
        dt=0.002,
        integral_limit=1.0,
        torque_limit=87.0       # Franka Panda typical joint torque limit
    ):
        """
        PID gains are scalars applied to all 7 joints.
        You may later extend to per-joint gain arrays if needed.
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.dt = dt
        self.integral_limit = integral_limit
        self.torque_limit = torque_limit

        # Integral memory for 7 joints
        self.integral_error = np.zeros(7)

        # Time tracking for optional dt recalculation
        self._last_time = time.time()

    def reset(self):
        """Reset accumulated integral error."""
        self.integral_error[:] = 0.0
        self._last_time = time.time()

    def compute(self, q_des, q_curr, qd_curr):
        """
        Compute joint torques for 7-DoF Franka arm.

        Args:
            q_des  : target joint positions (7,)
            q_curr : current joint positions (7,)
            qd_curr: current joint velocities (7,)

        Returns:
            torque (7,)
        """

        # Estimate time step automatically
        now = time.time()
        dt = now - self._last_time if self._last_time else self.dt
        self._last_time = now

        # --- Errors ---
        pos_error = q_des - q_curr
        vel_error = -qd_curr

        # --- Integral term with anti-windup ---
        self.integral_error += pos_error * dt
        self.integral_error = np.clip(self.integral_error, -self.integral_limit, self.integral_limit)

        # --- PID formula ---
        torque = (
            self.kp * pos_error
            + self.ki * self.integral_error
            + self.kd * vel_error
        )

        # --- Torque saturation (safety) ---
        torque = np.clip(torque, -self.torque_limit, self.torque_limit)

        return torque