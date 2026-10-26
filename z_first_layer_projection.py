'''
This script takes a 3D stack and generates a 2D projection of its surface layer.
Good when the surface is curved.

workflow:
1. read stack
2. find the surface height map with z_surface.surface_z (blur, first-layer
   threshold, local max in z, median filter)
3. sample the stack at those z's

parameters:
    r_blur: Gaussian blur sigma (px); large enough to cover characteristic features
    peak_percentage: fraction of per-pixel peak intensity used as threshold
    half_window: half-width of z window for local max projection
    smooth_ker: median-filter kernel size applied to the chosen z indices

outputs:
    *-surf.tif: 2D surface projection; same XY size as input stack
    *-record.tif: 3D mask (16-bit), projected pixels marked 4096; same XYZ as input

tips:
Open the -record mask in Fiji and merge it to the input stack to visualize
which pixels are taken.
'''

import os
import re

import numpy as np
import tifffile as tiff

from z_surface import surface_z

folder = "D:\\Ruoheng_Li\\20261008-ROCKibead_staining"
r_blur = 30
half_window = 2
peak_percentage = 0.7
smooth_ker = 40

record_value = 4096

#pattern = re.compile(r'0603-e[0-9]-lamA-[0-9]\.tif')
pattern = re.compile(r'1008-ROCKibead6h-c2-v-20x-pha\.tif')


for filename in os.listdir(folder):
    match = pattern.match(filename)
    if not match:
        continue

    input_path = os.path.join(folder, filename)
    projection_path = input_path.removesuffix('.tif') + '-surf.tif'
    record_path = input_path.removesuffix('.tif') + '-record.tif'

    stack = tiff.imread(input_path)
    if stack.ndim != 3:
        raise ValueError("Input image must be a grayscale z-stack (Z, Y, X).")

    z, y, x = stack.shape

    smooth_z = surface_z(
        stack,
        r_blur=r_blur,
        peak_percentage=peak_percentage,
        half_window=half_window,
        smooth_ker=smooth_ker,
    )
    surf_z_idx = np.clip(np.round(smooth_z).astype(np.int32), 0, z - 1)

    y_mesh, x_mesh = np.meshgrid(np.arange(y), np.arange(x), indexing='ij')
    projection = stack[surf_z_idx, y_mesh, x_mesh]

    final_z = np.zeros((z, y, x), dtype=np.uint16)
    final_z[surf_z_idx, y_mesh, x_mesh] = record_value

    tiff.imwrite(projection_path, projection)
    tiff.imwrite(record_path, final_z)
