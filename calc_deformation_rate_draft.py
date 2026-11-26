import numpy as np

x=[]
y=[]
z=[]
dx=1
dy=1
dt=1

# Spatial derivatives
# Arrays have shape (time, y, x)

x_Y, x_X = np.gradient(x, dy, dx, axis=(1, 2))
y_Y, y_X = np.gradient(y, dy, dx, axis=(1, 2))
z_Y, z_X = np.gradient(z, dy, dx, axis=(1, 2))

# Tangent matrices
A = np.zeros((*x.shape, 3, 2))

A[..., 0, 0] = x_X
A[..., 0, 1] = x_Y
A[..., 1, 0] = y_X
A[..., 1, 1] = y_Y
A[..., 2, 0] = z_X
A[..., 2, 1] = z_Y

# Surface metric
g = A.swapaxes(-1, -2) @ A


# Reference and deformed metrics for each interval
G = g[:-1]   # Previous frame
g_next = g[1:]  # Current frame

# Eigen-decomposition of reference metric
eigvals_G, eigvecs_G = np.linalg.eigh(G)

# Construct inverse square root of reference metric
G_inv_sqrt = (
    eigvecs_G
    @ (np.eye(2) * eigvals_G[..., None, :]**(-0.5))
    @ eigvecs_G.swapaxes(-1, -2)
)

# Transform into an orthonormal reference basis
C = G_inv_sqrt @ g_next @ G_inv_sqrt

# Calculate eigenvalues and eigenvectors
eigvals_C, eigvecs_C = np.linalg.eigh(C)

# Incremental principal stretches
stretches = np.sqrt(eigvals_C)

lambda_min = stretches[..., 0]
lambda_max = stretches[..., 1]

strain_rate_min = (lambda_min - 1) / dt
strain_rate_max = (lambda_max - 1) / dt
GL_rate_min = (lambda_min**2 - 1) / (2 * dt)
GL_rate_max = (lambda_max**2 - 1) / (2 * dt)
log_rate_min = np.log(lambda_min) / dt
log_rate_max = np.log(lambda_max) / dt

area_rate = (
    np.log(lambda_min) + np.log(lambda_max)
) / dt

directions_xy = G_inv_sqrt @ eigvecs_C
directions_3d = A[:-1] @ directions_xy

p_min = directions_3d[..., :, 0]
p_max = directions_3d[..., :, 1]

theta_min = np.arctan2(p_min[..., 1], p_min[..., 0])
theta_max = np.arctan2(p_max[..., 1], p_max[..., 0])