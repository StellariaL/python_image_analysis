import numpy as np

u=[]
v=[]
w=[]
z0=[]
dx=1
dy=1


# Calculate spatial derivatives
z0_y, z0_x = np.gradient(z0, dy, dx)
u_y, u_x = np.gradient(u, dy, dx)
v_y, v_x = np.gradient(v, dy, dx)
w_y, w_x = np.gradient(w, dy, dx)

# Construct tangent matrices
# Shape: (height, width, 3, 2)

A0 = np.zeros((*u.shape, 3, 2))
A0[..., 0, 0] = 1
A0[..., 1, 1] = 1
A0[..., 2, 0] = z0_x
A0[..., 2, 1] = z0_y

A1 = A0.copy()

A1[..., 0, 0] += u_x
A1[..., 0, 1] += u_y
A1[..., 1, 0] += v_x
A1[..., 1, 1] += v_y
A1[..., 2, 0] += w_x
A1[..., 2, 1] += w_y

G = np.matmul(A0.swapaxes(-1, -2), A0)
g = np.matmul(A1.swapaxes(-1, -2), A1)

E = 0.5 * (g - G)

# Eigen-decomposition of the initial metric
eigvals_G, eigvecs_G = np.linalg.eigh(G)

# Construct G^(-1/2)
G_inv_sqrt = (
    eigvecs_G
    @ np.einsum('...i,ij->...ij',
                eigvals_G**(-0.5), np.eye(2))
    @ eigvecs_G.swapaxes(-1, -2)
)

# Transform into an orthonormal reference basis
C = G_inv_sqrt @ g @ G_inv_sqrt

# Calculate eigenvalues and eigenvectors
eigvals_C, eigvecs_C = np.linalg.eigh(C)

# Principal stretches
stretches = np.sqrt(eigvals_C)

lambda_min = stretches[..., 0]
lambda_max = stretches[..., 1]

strain_min = lambda_min - 1
strain_max = lambda_max - 1

E_min = 0.5 * (lambda_min**2 - 1)
E_max = 0.5 * (lambda_max**2 - 1)

# Principal directions in original material coordinates
directions_xy = G_inv_sqrt @ eigvecs_C

# Convert to 3D tangent directions
directions_3d = A0 @ directions_xy

# Maximum principal stretch direction
p_max = directions_3d[..., :, 1]

# Minimum principal stretch direction
p_min = directions_3d[..., :, 0]

theta_max = np.arctan2(p_max[..., 1], p_max[..., 0])
theta_min = np.arctan2(p_min[..., 1], p_min[..., 0])

area_ratio = lambda_min * lambda_max
area_strain = area_ratio - 1
anisotropy = np.log(lambda_max / lambda_min)