'''
Surface detection in a 3D stack whose object surface is curved.

For each (y, x) pixel it finds the z of the first layer of signal, giving a
single-valued height map z_surface(y, x) in units of z slices.

workflow:
1. apply Gaussian blur to each slice
2. for each pixel, find the first z slice in the blurred stack (from z=0 up to
   the peak) that exceeds a local intensity threshold (peak_percentage x peak)
3. take the brightest z in a window centered on that threshold slice
4. median-filter the resulting z indices

parameters:
    r_blur: Gaussian blur sigma (px); large enough to cover characteristic features
    peak_percentage: fraction of per-pixel peak intensity used as threshold
    half_window: half-width of z window for the local max
    smooth_ker: median-filter kernel size applied to the chosen z indices

Used by z_first_layer_projection.py (single stack -> surface projection),
z_surface_timelapse.py (4D stack -> one height map per timepoint), and
z_surface_projection.py (height map -> max projection in a z window).
'''

import cv2
import numpy as np
from scipy.ndimage import median_filter


def blur_slices(stack: np.ndarray, r_blur: int) -> np.ndarray:
    """Gaussian blur each z slice of the stack, collected as float32."""
    z, y, x = stack.shape
    g_blur_k = 2 * r_blur + 1
    # cv2 rejects the big-endian uint16 that ImageJ-written tifs memmap as;
    # blur in the stack's own dtype so the result does not depend on the source
    native_dtype = stack.dtype.newbyteorder('=')

    blurred = np.empty((z, y, x), dtype=np.float32)
    for zi in range(z):
        blurred[zi] = cv2.GaussianBlur(
            np.ascontiguousarray(stack[zi], dtype=native_dtype),
            (g_blur_k, g_blur_k),
            sigmaX=r_blur,
        )
    return blurred


def find_threshold_z(blurred: np.ndarray, peak_percentage: float) -> np.ndarray:
    """First z at or above peak_percentage x local peak, searching z=0 .. peak_z."""
    z, _, _ = blurred.shape
    peak_z = np.argmax(blurred, axis=0)
    peak_intensity = np.take_along_axis(
        blurred, peak_z[np.newaxis, :, :], axis=0
    )[0]
    local_threshold = peak_intensity * peak_percentage

    z_indices = np.arange(z, dtype=np.int32)[:, np.newaxis, np.newaxis]
    in_search = z_indices <= peak_z[np.newaxis, :, :]
    above = blurred >= local_threshold[np.newaxis, :, :]
    z_candidates = np.where(in_search & above, z_indices, z + 1)
    threshold_z = z_candidates.min(axis=0)

    no_hit = threshold_z > z
    threshold_z[no_hit] = peak_z[no_hit]
    return threshold_z


def local_max_z(
    stack: np.ndarray,
    center_z: np.ndarray,
    half_window: int,
) -> np.ndarray:
    """Max-intensity z in a window centered on center_z for each (y, x)."""
    z, y, x = stack.shape
    zrange = 2 * half_window + 1
    window = (np.arange(zrange) - half_window).reshape(zrange, 1, 1)

    local_z = center_z[np.newaxis, :, :] + window
    local_z = np.clip(local_z, 0, z - 1)

    y_ind = np.broadcast_to(np.arange(y)[:, None], (zrange, y, x))
    x_ind = np.broadcast_to(np.arange(x)[None, :], (zrange, y, x))
    local_intensities = stack[local_z, y_ind, x_ind]

    local_max_offset = np.argmax(local_intensities, axis=0)
    y_mesh, x_mesh = np.meshgrid(np.arange(y), np.arange(x), indexing='ij')
    return local_z[local_max_offset, y_mesh, x_mesh]


def surface_z(
    stack: np.ndarray,
    r_blur: int,
    peak_percentage: float,
    half_window: int,
    smooth_ker: int,
) -> np.ndarray:
    """
    Height map of the surface in a (Z, Y, X) stack, as float32 z slice indices.

    Returned unrounded so that interpolating the map between pixels gives a
    sub-slice z; the per-pixel values themselves are whole slices.
    """
    if stack.ndim != 3:
        raise ValueError("Input must be a grayscale z-stack (Z, Y, X).")

    blurred = blur_slices(stack, r_blur)
    threshold_z = find_threshold_z(blurred, peak_percentage)
    max_z = local_max_z(stack, threshold_z, half_window)

    smooth_z = median_filter(max_z.astype(np.float64), size=smooth_ker)
    return smooth_z.astype(np.float32)


def sample_at_z(stack: np.ndarray, z_map: np.ndarray) -> np.ndarray:
    """Sample the stack at the nearest z slice of z_map, giving a 2D projection."""
    z, y, x = stack.shape
    z_idx = np.clip(np.round(z_map).astype(np.int32), 0, z - 1)
    y_mesh, x_mesh = np.meshgrid(np.arange(y), np.arange(x), indexing='ij')
    return stack[z_idx, y_mesh, x_mesh]


def max_around_z(
    stack: np.ndarray,
    z_map: np.ndarray,
    layers_top: int,
    layers_bottom: int,
) -> np.ndarray:
    """Max intensity in a z window around z_map at each (y, x).

    The window is the rounded surface slice, plus layers_top slices toward the
    top of the stack (smaller z) and layers_bottom slices toward the bottom
    (larger z). Slice 0 is the top. Slices past either end are dropped.
    """
    if stack.ndim != 3:
        raise ValueError(f"stack must be (Z, Y, X), got shape {stack.shape}.")
    if layers_top < 0 or layers_bottom < 0:
        raise ValueError(
            f"Layer counts must be >= 0, got top {layers_top}, "
            f"bottom {layers_bottom}."
        )
    n_z, n_y, n_x = stack.shape
    if z_map.shape != (n_y, n_x):
        raise ValueError(
            f"z_map shape {z_map.shape} does not match the stack xy {(n_y, n_x)}."
        )
    if not np.isfinite(z_map).all():
        raise ValueError("z_map contains non-finite heights.")

    z_idx = np.clip(np.round(z_map).astype(np.int32), 0, n_z - 1)
    y_idx = np.arange(n_y)[:, None]
    x_idx = np.arange(n_x)
    best = None
    for offset in range(-int(layers_top), int(layers_bottom) + 1):
        plane = stack[np.clip(z_idx + offset, 0, n_z - 1), y_idx, x_idx]
        if best is None:
            best = np.array(plane, copy=True)
        else:
            np.maximum(best, plane, out=best)
    return best
