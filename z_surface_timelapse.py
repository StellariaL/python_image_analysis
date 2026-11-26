"""
Compute one surface height map per timepoint of a 4D (T, Z, Y, X) time-lapse.

The surface is found with the same logic as z_first_layer_projection.py, shared
through z_surface.py. The result is a stack of height maps, z_surface(t, y, x)
in units of z slices, which piv_forward_trace.py interpolates to give a z for
any traced (x, y) at any timepoint.

The surface step is the slow part of the pipeline (~20 s per timepoint), so it
is computed once and cached here rather than recomputed during tracing.

Nothing here is channel-specific; point STACK_PATH at any (T, Z, Y, X) tif.
Set T_RANGE to a couple of timepoints first and check the QC projections before
committing to the full run.

outputs:
    *-zsurf.tif: float32 (T, Y, X) height map stack, in z slice units.
        Opens in Fiji as a height map; the t axis holds only the timepoints
        listed in the json, not necessarily all timepoints of the input.
    *-zsurf-mask.tif: uint8 (T, Z, Y, X) binary mask, same shape as the input.
        The rounded surface voxel at each (t, y, x) is 255 and every other
        voxel is 0, the same marking as the -record.tif from
        z_first_layer_projection.py. Timepoints outside T_RANGE stay empty
        so the mask still merges onto the input stack.
    *-zsurf.json: source path, surface parameters, traced timepoints, and the
        voxel scales, so downstream scripts inherit units instead of
        redeclaring them.
    *-surf-t{t}.tif: surface intensity projection for each QC timepoint, to
        check the surface actually follows the tissue.
"""

import json
import os
import time

import numpy as np
import tifffile as tiff

from z_surface import sample_at_z, surface_z

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
STACK_PATH = r"D:\Ruoheng_Li\20261019-actin_live\1019-actinlive-e1-v-10x-actin-t23-t72.tif"
OUT_DIR = None  # None: alongside STACK_PATH

T_RANGE = None  # (start, stop) timepoints, stop exclusive; None for all
QC_TIMEPOINTS = []  # timepoints to also save a surface projection for

# surface detection, as tuned on actin in z_first_layer_projection.py
R_BLUR = 40
PEAK_PERCENTAGE = 0.75
HALF_WINDOW = 2
SMOOTH_KER = 35

# voxel size, recorded in the json and used by everything downstream
XY_UM_PER_PX = 0.6745408
Z_UM_PER_SLICE = 2.5
# ─────────────────────────────────────────────


def output_paths(stack_path: str, out_dir: str | None) -> tuple[str, str, str, str]:
    """(zsurf tif, zsurf json, projection template, surface mask) for an input."""
    directory = out_dir if out_dir is not None else os.path.dirname(stack_path)
    stem = os.path.basename(stack_path).removesuffix('.tif')
    return (
        os.path.join(directory, f"{stem}-zsurf.tif"),
        os.path.join(directory, f"{stem}-zsurf.json"),
        os.path.join(directory, stem + "-surf-t{}.tif"),
        os.path.join(directory, f"{stem}-zsurf-mask.tif"),
    )


def mask_planes(
    z_surfaces: np.ndarray,
    t_indices: np.ndarray,
    n_t: int,
    n_z: int,
):
    """Yield (Y, X) pages of a uint8 mask with one surface voxel per column.

    The rounded height at each computed (t, y, x) is marked 255. Timepoints
    that were not computed, and every non-surface voxel, stay 0. Pages are
    yielded in (t, z) order so the written file has the input's (T, Z, Y, X)
    shape.
    """
    by_t = {int(t): z_surfaces[i] for i, t in enumerate(t_indices)}
    n_y, n_x = z_surfaces.shape[1:]
    y_idx = np.arange(n_y)[:, None]
    x_idx = np.arange(n_x)
    blank = np.zeros((n_y, n_x), dtype=np.uint8)
    for t in range(n_t):
        z_map = by_t.get(t)
        if z_map is None:
            for _ in range(n_z):
                yield blank
            continue
        volume = np.zeros((n_z, n_y, n_x), dtype=np.uint8)
        z_idx = np.clip(np.round(z_map).astype(np.int32), 0, n_z - 1)
        volume[z_idx, y_idx, x_idx] = 255
        yield from volume


def timepoints(n_t: int, t_range: tuple[int, int] | None) -> np.ndarray:
    if t_range is None:
        return np.arange(n_t)
    start, stop = t_range
    if not 0 <= start < stop <= n_t:
        raise ValueError(f"T_RANGE {t_range} outside the stack's {n_t} timepoints.")
    return np.arange(start, stop)


def main() -> None:
    zsurf_path, json_path, projection_template, mask_path = output_paths(
        STACK_PATH, OUT_DIR
    )

    stack = tiff.memmap(STACK_PATH)
    if stack.ndim != 4:
        raise ValueError(
            f"Expected a 4D (T, Z, Y, X) time-lapse, got shape {stack.shape}. "
            "For a single z-stack use z_first_layer_projection.py."
        )
    n_t, n_z, n_y, n_x = stack.shape
    t_indices = timepoints(n_t, T_RANGE)
    print(f"{STACK_PATH}: {stack.shape} {stack.dtype}, "
          f"computing {len(t_indices)} surface(s)")

    z_surfaces = np.empty((len(t_indices), n_y, n_x), dtype=np.float32)
    for i, t in enumerate(t_indices):
        started = time.time()
        # np.asarray pulls the timepoint off the memmap in one read
        volume = np.asarray(stack[t])
        z_surfaces[i] = surface_z(
            volume,
            r_blur=R_BLUR,
            peak_percentage=PEAK_PERCENTAGE,
            half_window=HALF_WINDOW,
            smooth_ker=SMOOTH_KER,
        )
        if t in QC_TIMEPOINTS:
            projection_path = projection_template.format(t)
            tiff.imwrite(projection_path, sample_at_z(volume, z_surfaces[i]))
            print(f"  Saved {projection_path}")
        print(f"  t={t}: z {z_surfaces[i].min():.0f}-{z_surfaces[i].max():.0f} "
              f"({time.time() - started:.1f} s)")

    tiff.imwrite(zsurf_path, z_surfaces, compression='zlib')
    print(f"Saved {zsurf_path} {z_surfaces.shape}")

    mask_shape = (n_t, n_z, n_y, n_x)
    tiff.imwrite(
        mask_path,
        mask_planes(z_surfaces, t_indices, n_t, n_z),
        shape=mask_shape,
        dtype=np.uint8,
        imagej=True,
        metadata={'axes': 'TZYX'},
        compression='zlib',
    )
    print(f"Saved {mask_path} {mask_shape}")

    metadata = {
        "stack_path": STACK_PATH,
        "stack_shape": [n_t, n_z, n_y, n_x],
        "t_index": t_indices.tolist(),
        "r_blur": R_BLUR,
        "peak_percentage": PEAK_PERCENTAGE,
        "half_window": HALF_WINDOW,
        "smooth_ker": SMOOTH_KER,
        "xy_um_per_px": XY_UM_PER_PX,
        "z_um_per_slice": Z_UM_PER_SLICE,
    }
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
