"""
Forward-trace a grid lattice through PIVlab displacement fields, reading z off
precomputed surface height maps.

A grid of lattice points is laid down on the starting timepoint with a fixed
interval, and each point is advected one frame at a time:

    x(t+1) = x(t) + u(x(t), y(t))
    y(t+1) = y(t) + v(x(t), y(t))
    z(t+1) = z_surface(t+1) at (x(t+1), y(t+1))

u and v come from the PIVlab ASCII export (px/frame, one file per timepoint
transition), bilinearly interpolated off the PIV node lattice. z comes from the
height map stack written by z_surface_timelapse.py, bilinearly interpolated off
the pixel grid. Coordinates stay in px and z slices. The voxel scales and the
minutes per frame travel in the metadata so piv_trace_deformation.py and
calc_deformation.py can convert to um and to rates per minute.

The PIV was run on a 2D max projection, so the tracing is of projected xy
motion with z read off the surface afterwards. That holds while the surface is a
single-valued height field and the motion is mostly in-plane.

Points that leave the PIV node domain, or whose surface height is missing,
become NaN in x, y, and z and stay NaN for all later timepoints. lost_at
records when each point went. Arrays are (time, y, x): axis 0 is time, axis 1
is the material Y index, and axis 2 is the material X index.

outputs:
    *-trace-t{start}-i{interval}.npz: x_px, y_px, z_slice each (n_t, ny, nx),
        t_index (n_t,), lost_at (ny, nx), and meta_json holding the starting
        timepoint, grid interval, frame duration, voxel scales and source paths.
    *-trace-t{start}-i{interval}-grid.tif: uint8 (T, Y, X) binary stack. Each
        frame is the xy lattice at that timepoint, z ignored, drawn 255 on 0.
        T, Y, X match QC_OVERLAY_TIF and untraced frames stay black, so the
        stack merges onto the max projection. A gap in a line is a point that
        left the PIV domain.
    *-trace-t{start}-i{interval}-qc.png: the lattice at the first and last
        traced timepoint over the PIV source image. If the lattice drifts
        against the visible tissue motion, the v sign convention is wrong.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import tifffile as tiff
from scipy.interpolate import RegularGridInterpolator

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
PIV_DIR = r"D:\Ruoheng_Li\20261031-actinlive_failed"
PIV_TEMPLATE = "PIVlab_{:04d}.txt"
PIV_INDEX_OFFSET = 1  # file index of the step t -> t+1, i.e. t + offset
ZSURF_PATH = r"D:\Ruoheng_Li\20261031-actinlive_failed\1031-actinlive-e2-d-10x-actin-t1-t54-zsurf.tif"
OUT_STEM = r"D:\Ruoheng_Li\20261031-actinlive_failed\PIVlab_"

START_T = 0  # timepoint the lattice is laid down on, 0-based as in the tif
END_T = None  # last timepoint to trace to; None: as far as the data allows
GRID_INTERVAL_PX = 10
GRID_MARGIN_PX = 0  # inset from the edge of the PIV node domain
FRAME_DT_MIN = 5  # minutes between consecutive timepoints; required

EXCLUDE_VECTOR_TYPES = ()  # e.g. (2,) to drop PIVlab-interpolated vectors

QC_OVERLAY_TIF = r"D:\Ruoheng_Li\20261031-actinlive_failed\e2-d-10x-nuclei-maxproj.tif"
# ─────────────────────────────────────────────


def piv_path(t: int) -> str:
    """Path of the PIVlab file carrying the step from t to t+1."""
    return os.path.join(PIV_DIR, PIV_TEMPLATE.format(t + PIV_INDEX_OFFSET))


def load_piv(path: str, exclude_types: tuple[int, ...] = ()) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read a PIVlab ASCII export into (x_nodes, y_nodes, u, v).

    u and v come out shaped (len(x_nodes), len(y_nodes)), in px/frame.
    """
    table = np.genfromtxt(path, delimiter=',', skip_header=3)
    if table.ndim != 2 or table.shape[1] != 5:
        raise ValueError(f"{path}: expected 5 columns x,y,u,v,vector_type, "
                         f"got shape {table.shape}")
    x, y, u, v, vector_type = table.T

    x_nodes = np.unique(x)
    y_nodes = np.unique(y)
    shape = (x_nodes.size, y_nodes.size)
    if x.size != x_nodes.size * y_nodes.size:
        raise ValueError(f"{path}: {x.size} rows do not fill a "
                         f"{shape[0]} x {shape[1]} node lattice")
    # PIVlab writes x slowest-varying, so a plain reshape lands on (x, y).
    # Check it rather than trust it: a different export order would otherwise
    # silently transpose the displacement field.
    if not (np.array_equal(x.reshape(shape),
                           np.broadcast_to(x_nodes[:, None], shape))
            and np.array_equal(y.reshape(shape),
                               np.broadcast_to(y_nodes[None, :], shape))):
        raise ValueError(f"{path}: node ordering is not x-major as expected")

    u = u.reshape(shape).copy()
    v = v.reshape(shape).copy()
    if exclude_types:
        dropped = np.isin(vector_type.reshape(shape), exclude_types)
        u[dropped] = np.nan
        v[dropped] = np.nan
    return x_nodes, y_nodes, u, v


def displacement_interpolators(path: str, exclude_types: tuple[int, ...] = ()):
    """Bilinear u and v interpolators over the PIV nodes, queried as (x, y)."""
    x_nodes, y_nodes, u, v = load_piv(path, exclude_types)
    options = dict(bounds_error=False, fill_value=np.nan)
    return (
        RegularGridInterpolator((x_nodes, y_nodes), u, **options),
        RegularGridInterpolator((x_nodes, y_nodes), v, **options),
        x_nodes,
        y_nodes,
    )


def surface_interpolator(zsurf_path: str, row: int) -> RegularGridInterpolator:
    """Bilinear height map interpolator for one timepoint, queried as (y, x)."""
    z_map = tiff.imread(zsurf_path, key=row).astype(np.float64)
    n_y, n_x = z_map.shape
    return RegularGridInterpolator(
        (np.arange(n_y), np.arange(n_x)),
        z_map,
        bounds_error=False,
        fill_value=np.nan,
    )


def interpolate_at(interp: RegularGridInterpolator,
                   first: np.ndarray,
                   second: np.ndarray) -> np.ndarray:
    """Evaluate interp on paired coordinates, leaving NaN inputs as NaN."""
    values = np.full(first.shape, np.nan)
    finite = np.isfinite(first) & np.isfinite(second)
    if finite.any():
        values[finite] = interp(np.column_stack([first[finite], second[finite]]))
    return values


def initial_grid(x_nodes: np.ndarray,
                 y_nodes: np.ndarray,
                 interval: float,
                 margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Lattice spanning the PIV node domain, shaped (ny, nx)."""
    x_start, x_stop = x_nodes[0] + margin, x_nodes[-1] - margin
    y_start, y_stop = y_nodes[0] + margin, y_nodes[-1] - margin
    if x_start >= x_stop or y_start >= y_stop:
        raise ValueError(f"GRID_MARGIN_PX {margin} leaves no room inside the "
                         f"PIV domain x {x_nodes[0]}-{x_nodes[-1]}, "
                         f"y {y_nodes[0]}-{y_nodes[-1]}")
    x_positions = np.arange(x_start, x_stop + 1e-9, interval)
    y_positions = np.arange(y_start, y_stop + 1e-9, interval)
    return np.meshgrid(x_positions, y_positions)  # both (ny, nx)


def traced_timepoints(start_t: int,
                      end_t: int | None,
                      surface_rows: dict[int, int]) -> list[int]:
    """Timepoints reachable from start_t given the PIV files and height maps."""
    if start_t not in surface_rows:
        raise ValueError(f"No surface height map for START_T={start_t}; "
                         f"available timepoints: {sorted(surface_rows)}")
    reached = [start_t]
    t = start_t
    while end_t is None or t < end_t:
        if t + 1 not in surface_rows or not os.path.exists(piv_path(t)):
            break
        reached.append(t + 1)
        t += 1
    if len(reached) == 1:
        raise ValueError(f"Nothing to trace from t={start_t}: missing "
                         f"{piv_path(start_t)} or the t={start_t + 1} height map")
    return reached


def first_nan_timepoint(x_px: np.ndarray, t_index: np.ndarray) -> np.ndarray:
    """For each lattice point, the timepoint it was first lost at, else -1."""
    lost = np.isnan(x_px)
    ever_lost = lost.any(axis=0)
    lost_at = np.where(ever_lost, t_index[lost.argmax(axis=0)], -1)
    return lost_at.astype(np.int32)


def blank_incomplete(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """NaN out every coordinate of a point that is missing any one of them.

    Returns the mask of points that were blanked. Later frames stay blank
    because the next step interpolates displacements from these coordinates.
    """
    missing = ~(np.isfinite(x) & np.isfinite(y) & np.isfinite(z))
    x[missing] = np.nan
    y[missing] = np.nan
    z[missing] = np.nan
    return missing


def series_shape(path: str) -> tuple[int, ...]:
    """Shape of the first series, without reading the pixel data."""
    with tiff.TiffFile(path) as handle:
        return tuple(handle.series[0].shape)


def grid_canvas_shape(overlay_tif: str,
                      zsurf_path: str,
                      t_index: np.ndarray) -> tuple[int, int, int]:
    """(T, Y, X) for the binary grid, aligned to the max projection when set."""
    if overlay_tif:
        shape = series_shape(overlay_tif)
        if len(shape) == 3:
            n_t, n_y, n_x = shape
        elif len(shape) == 2:
            n_y, n_x = shape
            n_t = int(t_index[-1]) + 1
        else:
            raise ValueError(f"{overlay_tif}: expected a (T, Y, X) or (Y, X) "
                             f"max projection, got shape {shape}")
        source = overlay_tif
    else:
        shape = series_shape(zsurf_path)
        n_y, n_x = shape[-2:]
        n_t = int(t_index[-1]) + 1
        source = zsurf_path
    if int(t_index[-1]) >= n_t or int(t_index[0]) < 0:
        raise ValueError(f"Traced timepoints t={int(t_index[0])}-"
                         f"{int(t_index[-1])} do not fit the {n_t}-frame "
                         f"canvas from {source}")
    return int(n_t), int(n_y), int(n_x)


def paint_segment(image: np.ndarray,
                  x0: int, y0: int, x1: int, y1: int) -> None:
    """Draw one lattice edge, keeping the part that lands inside the image."""
    n = max(abs(x1 - x0), abs(y1 - y0))
    if n == 0:
        return
    xs = np.rint(np.linspace(x0, x1, n + 1)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, n + 1)).astype(np.int32)
    height, width = image.shape
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    image[ys[inside], xs[inside]] = 255


def paint_polyline(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> None:
    """Draw one grid line, breaking it wherever a point was lost."""
    finite = np.isfinite(xs) & np.isfinite(ys)
    if not finite.any():
        return
    xi = np.zeros(xs.shape, dtype=np.int32)
    yi = np.zeros(ys.shape, dtype=np.int32)
    xi[finite] = np.rint(xs[finite]).astype(np.int32)
    yi[finite] = np.rint(ys[finite]).astype(np.int32)
    height, width = image.shape
    inside = finite & (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    image[yi[inside], xi[inside]] = 255
    for k in range(xs.size - 1):
        if finite[k] and finite[k + 1]:
            paint_segment(image, int(xi[k]), int(yi[k]),
                          int(xi[k + 1]), int(yi[k + 1]))


def paint_lattice(image: np.ndarray, x_px: np.ndarray, y_px: np.ndarray) -> None:
    """Draw both families of lattice lines into one (Y, X) frame."""
    for row in range(x_px.shape[0]):
        paint_polyline(image, x_px[row], y_px[row])
    for col in range(x_px.shape[1]):
        paint_polyline(image, x_px[:, col], y_px[:, col])


def save_grid_stack(path: str,
                    x_px: np.ndarray,
                    y_px: np.ndarray,
                    t_index: np.ndarray,
                    overlay_tif: str,
                    zsurf_path: str) -> None:
    """Write the xy lattice at every timepoint as a binary stack."""
    n_t, n_y, n_x = grid_canvas_shape(overlay_tif, zsurf_path, t_index)
    stack = np.zeros((n_t, n_y, n_x), dtype=np.uint8)
    for row, t in enumerate(t_index):
        paint_lattice(stack[int(t)], x_px[row], y_px[row])
    tiff.imwrite(
        path,
        stack,
        imagej=True,
        metadata={'axes': 'TYX'},
        compression='zlib',
    )
    print(f"Saved {path} {stack.shape}")


def save_qc_overlay(path: str,
                    x_px: np.ndarray,
                    y_px: np.ndarray,
                    t_index: np.ndarray,
                    overlay_tif: str) -> None:
    """Draw the lattice at the first and last traced timepoint over the image."""
    rows = [0, len(t_index) - 1]
    fig, axes = plt.subplots(1, len(rows), figsize=(11, 5.6))
    for ax, row in zip(np.atleast_1d(axes), rows):
        t = int(t_index[row])
        ax.imshow(tiff.imread(overlay_tif, key=t), cmap='gray')
        # lattice lines in both directions make the deformation visible
        for line_x, line_y in zip(x_px[row], y_px[row]):
            ax.plot(line_x, line_y, color='#ffcc00', lw=0.5, alpha=0.9)
        for line_x, line_y in zip(x_px[row].T, y_px[row].T):
            ax.plot(line_x, line_y, color='#ffcc00', lw=0.5, alpha=0.9)
        ax.set_title(f"t = {t}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {path}")


def main() -> None:
    if FRAME_DT_MIN is None or not (FRAME_DT_MIN > 0):
        raise ValueError("Set FRAME_DT_MIN to the minutes between timepoints")

    json_path = ZSURF_PATH.removesuffix('.tif') + '.json'
    with open(json_path) as f:
        surface_meta = json.load(f)
    surface_rows = {t: i for i, t in enumerate(surface_meta['t_index'])}

    t_index = np.array(traced_timepoints(START_T, END_T, surface_rows))
    print(f"Tracing t={t_index[0]} to t={t_index[-1]} "
          f"({len(t_index)} timepoints)")

    _, _, x_nodes, y_nodes = displacement_interpolators(piv_path(START_T))
    x_grid, y_grid = initial_grid(
        x_nodes, y_nodes, GRID_INTERVAL_PX, GRID_MARGIN_PX
    )
    n_y, n_x = x_grid.shape
    print(f"Grid {n_y} x {n_x} points at {GRID_INTERVAL_PX} px interval, "
          f"x {x_grid[0, 0]:.0f}-{x_grid[0, -1]:.0f}, "
          f"y {y_grid[0, 0]:.0f}-{y_grid[-1, 0]:.0f}")

    x_px = np.full((len(t_index), n_y, n_x), np.nan, dtype=np.float64)
    y_px = np.full_like(x_px, np.nan)
    z_slice = np.full_like(x_px, np.nan)

    x_px[0], y_px[0] = x_grid, y_grid
    z_slice[0] = interpolate_at(
        surface_interpolator(ZSURF_PATH, surface_rows[t_index[0]]),
        y_px[0], x_px[0],
    )
    blank_incomplete(x_px[0], y_px[0], z_slice[0])

    for step, t in enumerate(t_index[:-1]):
        u_interp, v_interp, _, _ = displacement_interpolators(
            piv_path(t), EXCLUDE_VECTOR_TYPES
        )
        u = interpolate_at(u_interp, x_px[step], y_px[step])
        v = interpolate_at(v_interp, x_px[step], y_px[step])
        x_px[step + 1] = x_px[step] + u
        y_px[step + 1] = y_px[step] + v
        z_slice[step + 1] = interpolate_at(
            surface_interpolator(ZSURF_PATH, surface_rows[t_index[step + 1]]),
            y_px[step + 1], x_px[step + 1],
        )
        lost = blank_incomplete(x_px[step + 1], y_px[step + 1], z_slice[step + 1])
        print(f"  t={t} -> {t + 1}: "
              f"|d| mean {np.nanmean(np.hypot(u, v)):.2f} px, {lost.sum()} lost")

    lost_at = first_nan_timepoint(x_px, t_index)
    out_path = f"{OUT_STEM}-trace-t{START_T}-i{GRID_INTERVAL_PX}.npz"
    metadata = {
        "start_t": int(t_index[0]),
        "end_t": int(t_index[-1]),
        "grid_interval_px": GRID_INTERVAL_PX,
        "grid_margin_px": GRID_MARGIN_PX,
        "grid_origin_px": [float(x_grid[0, 0]), float(y_grid[0, 0])],
        "grid_shape": [n_y, n_x],
        "exclude_vector_types": list(EXCLUDE_VECTOR_TYPES),
        "piv_dir": PIV_DIR,
        "piv_template": PIV_TEMPLATE,
        "piv_index_offset": PIV_INDEX_OFFSET,
        "zsurf_path": ZSURF_PATH,
        "xy_um_per_px": surface_meta['xy_um_per_px'],
        "z_um_per_slice": surface_meta['z_um_per_slice'],
        "frame_dt_min": FRAME_DT_MIN,
        "surface": {key: surface_meta[key] for key in
                    ("stack_path", "r_blur", "peak_percentage",
                     "half_window", "smooth_ker")},
    }
    np.savez_compressed(
        out_path,
        x_px=x_px.astype(np.float32),
        y_px=y_px.astype(np.float32),
        z_slice=z_slice.astype(np.float32),
        t_index=t_index,
        lost_at=lost_at,
        meta_json=np.array(json.dumps(metadata)),
    )
    print(f"Saved {out_path}: {np.sum(lost_at >= 0)} of {n_y * n_x} points "
          f"lost by t={t_index[-1]}")

    save_grid_stack(
        out_path.removesuffix('.npz') + '-grid.tif',
        x_px, y_px, t_index, QC_OVERLAY_TIF, ZSURF_PATH,
    )

    if QC_OVERLAY_TIF:
        save_qc_overlay(
            out_path.removesuffix('.npz') + '-qc.png',
            x_px, y_px, t_index, QC_OVERLAY_TIF,
        )


if __name__ == "__main__":
    main()
