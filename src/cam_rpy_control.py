from scipy.spatial.transform import Rotation as R
import numpy as np

# Current quaternion (x, y, z, w)
q = [0.653, 0.271, 0.271, 0.653]

# Convert to rotation object
r = R.from_quat(q)  # Note: scipy expects [x, y, z, w]

# Get rotation matrix
R_curr = r.as_matrix()
print(R_curr)

theta_deg = 15  # small rotation in degrees
theta_rad = np.deg2rad(theta_deg)

# Rotation matrix around y-axis
R_y = R.from_euler('z', theta_rad).as_matrix()

# Apply rotation: new rotation = R_y * R_curr
R_new = R_y @ R_curr
print(R_new)

q_new = R.from_matrix(R_new).as_quat()
print(q_new) # Output is in [x, y, z, w] format