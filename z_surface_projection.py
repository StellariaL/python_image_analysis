"""
Max-project a stack in a z window around a precomputed surface.

Reads the height maps written by z_surface_timelapse.py (*-zsurf.tif and the
json beside it). For each (y, x), the projection is the brightest voxel between
the surface and M_TOP slices toward the top of the stack, and N_BOTTOM slices
toward the bottom. The surface slice itself is included.

Slice 0 is the top of the stack, the same end surface_z searches from. A
surface at z = 10 with M_TOP = 2 and N_BOTTOM = 4 uses slices 8 through 14.
The window is clipped at the ends of the stack.

STACK_PATH can be the stack the surface was computed on, or another channel
with the same z count, xy size, and time indexing. One projection frame is
written per height map, in the same order, so frame i is timepoint t_index[i].

outputs:
    *-zproj-m{m}-n{n}.tif: same dtype as the stack, shape (T, Y, X).
"""

import json
import os

import numpy as np
import tifffile as tiff

from z_surface import max_around_z

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
ZSURF_PATH = r"D:\Ruoheng_Li\20261031\1031-actinlive-e1-v-10x-actin-t1-t16-zsurf.tif"
STACK_PATH = r"E:\headfold_archieved\20261031-actinlive_raw\1031-actinlive-e1-v-10x-nuclei-t1-t16.tif"
OUT_DIR = r"D:\Ruoheng_Li\20261031"  # None: alongside STACK_PATH

# slices from the rounded surface. Slice 0 is the top of the stack.
M_TOP = 2  # m: toward the top (smaller z)
N_BOTTOM = 3  # n: toward the bottom (larger z)
# ─────────────────────────────────────────────


def projection_path(
    stack_path: str,
    out_dir: str | None,
    layers_top: int,
    layers_bottom: int,
) -> str:
    """Output tif path for this stack and window."""
    directory = out_dir if out_dir is not None else os.path.dirname(stack_path)
    stem = os.path.basename(stack_path).removesuffix(".tif")
    return os.path.join(directory, f"{stem}-zproj-m{layers_top}-n{layers_bottom}.tif")


def zsurf_geometry(path: str) -> tuple[int, int, int]:
    """(n_maps, n_y, n_x) of a height-map tif, without reading the pixels."""
    with tiff.TiffFile(path) as handle:
        shape = tuple(handle.series[0].shape)
    if len(shape) == 2:
        return 1, int(shape[0]), int(shape[1])
    if len(shape) == 3:
        return int(shape[0]), int(shape[1]), int(shape[2])
    raise ValueError(
        f"{path}: expected a (T, Y, X) or (Y, X) height map, got shape {shape}."
    )


def load_zsurf_record(zsurf_path: str) -> dict:
    """Metadata json written beside the zsurf tif."""
    json_path = zsurf_path.removesuffix(".tif") + ".json"
    if not os.path.isfile(json_path):
        raise FileNotFoundError(
            f"No metadata at {json_path}. z_surface_timelapse.py writes it "
            "next to the zsurf tif."
        )
    with open(json_path) as f:
        meta = json.load(f)
    missing = [key for key in ("t_index", "stack_shape") if key not in meta]
    if missing:
        raise ValueError(f"{json_path} is missing {', '.join(missing)}.")
    return meta


def check_inputs(
    stack: np.ndarray,
    stack_path: str,
    zsurf_path: str,
    t_index: np.ndarray,
    n_maps: int,
    n_y: int,
    n_x: int,
    n_z_ref: int,
) -> None:
    """Confirm the stack lines up with the height maps before projecting."""
    if n_maps != len(t_index):
        raise ValueError(
            f"{zsurf_path} has {n_maps} height maps, but its json lists "
            f"{len(t_index)} timepoints."
        )
    if stack.ndim == 4:
        n_t, n_z, stack_y, stack_x = stack.shape
        outside = [int(t) for t in t_index if not 0 <= int(t) < n_t]
        if outside:
            raise ValueError(
                f"Surface timepoints {outside} fall outside {stack_path}, "
                f"which has {n_t} timepoints. Use a stack with the same time "
                "indexing as the surface."
            )
    elif stack.ndim == 3:
        n_z, stack_y, stack_x = stack.shape
        if len(t_index) != 1:
            raise ValueError(
                f"{stack_path} is a single z-stack, but the surface has "
                f"{len(t_index)} timepoints."
            )
    else:
        raise ValueError(
            f"{stack_path}: expected (T, Z, Y, X) or (Z, Y, X), "
            f"got shape {stack.shape}."
        )
    if (stack_y, stack_x) != (n_y, n_x):
        raise ValueError(
            f"{stack_path} xy is {(stack_y, stack_x)}, but the height maps "
            f"are {(n_y, n_x)}."
        )
    if n_z != n_z_ref:
        raise ValueError(
            f"{stack_path} has {n_z} z slices, but the surface was computed "
            f"on {n_z_ref}."
        )


def projection_planes(
    stack: np.ndarray,
    zsurf_path: str,
    t_index: np.ndarray,
    layers_top: int,
    layers_bottom: int,
):
    """Yield one (Y, X) max projection per height map, in zsurf order."""
    native = np.dtype(stack.dtype).newbyteorder("=")
    for i, t in enumerate(t_index):
        z_map = np.asarray(tiff.imread(zsurf_path, key=int(i)), dtype=np.float64)
        volume = np.asarray(stack if stack.ndim == 3 else stack[int(t)])
        projection = max_around_z(volume, z_map, layers_top, layers_bottom)
        if projection.dtype != native:
            projection = projection.astype(native)
        print(
            f"  t={int(t)}: z {z_map.min():.0f}-{z_map.max():.0f}, "
            f"projection {projection.min()}-{projection.max()}"
        )
        yield projection


def write_projection(
    zsurf_path: str,
    stack_path: str,
    out_path: str,
    layers_top: int,
    layers_bottom: int,
) -> None:
    """Write the windowed max projection of stack_path."""
    if layers_top < 0 or layers_bottom < 0:
        raise ValueError(
            f"M_TOP and N_BOTTOM must be >= 0, got {layers_top} and {layers_bottom}."
        )

    meta = load_zsurf_record(zsurf_path)
    t_index = np.asarray(meta["t_index"], dtype=np.int32)
    if t_index.ndim != 1 or len(t_index) == 0:
        raise ValueError("t_index in the zsurf json must be a non-empty list.")
    stack_shape = meta["stack_shape"]
    if len(stack_shape) != 4:
        raise ValueError(
            f"stack_shape in the zsurf json must be (T, Z, Y, X), got {stack_shape}."
        )
    n_z_ref, n_y_ref, n_x_ref = (int(v) for v in stack_shape[1:])

    n_maps, n_y, n_x = zsurf_geometry(zsurf_path)
    if (n_y, n_x) != (n_y_ref, n_x_ref):
        raise ValueError(
            f"{zsurf_path} xy is {(n_y, n_x)}, but its json records "
            f"{(n_y_ref, n_x_ref)}."
        )

    stack = tiff.memmap(stack_path)
    check_inputs(stack, stack_path, zsurf_path, t_index, n_maps, n_y, n_x, n_z_ref)
    print(
        f"{stack_path}: {stack.shape} {stack.dtype}, "
        f"{n_maps} frame(s), window m={layers_top} toward top, "
        f"n={layers_bottom} toward bottom"
    )

    native = np.dtype(stack.dtype).newbyteorder("=")
    tiff.imwrite(
        out_path,
        projection_planes(stack, zsurf_path, t_index, layers_top, layers_bottom),
        shape=(n_maps, n_y, n_x),
        dtype=native,
        imagej=True,
        metadata={"axes": "TYX"},
        compression="zlib",
    )
    print(f"Saved {out_path} {(n_maps, n_y, n_x)}")


def main() -> None:
    write_projection(
        ZSURF_PATH,
        STACK_PATH,
        projection_path(STACK_PATH, OUT_DIR, M_TOP, N_BOTTOM),
        M_TOP,
        N_BOTTOM,
    )


if __name__ == "__main__":
    main()
