import mujoco
import numpy as np

class FrankaGripper:
    """
    Clean API for the Franka Emika Panda gripper.
    Works with tendon-based gripper actuator (actuator8 in hand.xml).
    """

    def __init__(self, model, data):
        self.model = model
        self.data = data

        # Find actuator attached to tendon "split"
        self.act_id = 7
        
        # Finger joints
        self.j_f1 = model.joint("finger_joint1").qposadr[0]
        self.j_f2 = model.joint("finger_joint2").qposadr[0]

        # Limits from XML
        self.min_open = 0.0
        self.max_open = 0.04

        print(f"[GripperAPI] Loaded: actuator={self.act_id}, finger joints=({self.j_f1},{self.j_f2})")

    # ------------------ High-level API ------------------

    def open(self):
        """Fully open gripper (min force)."""
        self.data.ctrl[self.act_id] = 0     # 0 → open

    def close(self):
        """Fully close gripper (max force)."""
        self.data.ctrl[self.act_id] = 255   # 255 → strong close

    def set(self, force):
        """
        Set raw actuator command (0–255).
        force: raw control value
        """
        force = np.clip(force, 0, 255)
        self.data.ctrl[self.act_id] = force

    def set_percent(self, p):
        """
        Set gripper opening as % force.
        p: 0 → closed, 1 → fully open
        """
        p = np.clip(p, 0.0, 1.0)
        cmd = int((1 - p) * 255)  # p=1 → open (0), p=0 → closed (255)
        self.data.ctrl[self.act_id] = cmd

    # ------------------ Read current gripper state ------------------

    def get_opening(self):
        """
        Returns current finger spread distance in meters.
        Both fingers should be symmetric due to tendon/equality constraint.
        """
        f1 = self.data.qpos[self.j_f1]
        f2 = self.data.qpos[self.j_f2]
        return 0.5 * (f1 + f2)

    def get_percent_open(self):
        """Returns normalized opening [0,1]."""
        return self.get_opening() / self.max_open
