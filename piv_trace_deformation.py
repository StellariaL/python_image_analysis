"""
In-plane deformation of a traced grid lattice, from piv_forward_trace.py output.

For each lattice point, the 3D distance to its neighbour one interval away in x
is measured at the queried timepoint and divided by the same distance at the
starting timepoint. The ratio is a stretch: below 1 the pair has come together,
above 1 it has pulled apart. The same is done for the neighbour in y, giving two
scalar fields living on the initial lattice.

Distances are in um, so xy pixels and z slices are put on a common footing
using the voxel scales carried in the trace metadata. The last column (x) and
last row (y) have no neighbour and come out NaN.

outputs:
    *-stretch-t{t}.png: the x and y stretch fields as heatmaps on the initial
        lattice, red below 1, white at 1, blue above 1.
    *-stretch-t{t}.csv: the same fields in long format, if SAVE_CSV.
"""

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
TRACE_PATH = r"D:\Ruoheng_Li\20260818-actin-10x-live\all_PIVlab_data-trace-t16-i10.npz"
OUT_DIR = r"D:\Ruoheng_Li\20260818-actin-10x-live\t16-i10-in_plane_strain"  # None: alongside TRACE_PATH

TIMEPOINTS = range(17,48)  # timepoints to query; must be within the trace
COLOR_RANGE = 0.7  # colour scale spans 1 +- this; None: from the data
SAVE_CSV = False
# ─────────────────────────────────────────────

# grey, not the colormap's white, so lost points cannot be read as a stretch of 1
STRETCH_CMAP = mpl.colormaps['RdBu'].with_extremes(bad='#bdbdbd')


def load_trace(path: str) -> tuple[dict[str, np.ndarray], dict]:
    data = np.load(path)
    metadata = json.loads(str(data['meta_json']))
    return data, metadata


def positions_um(data: dict[str, np.ndarray],
                 metadata: dict,
                 row: int) -> np.ndarray:
    """Lattice coordinates at one traced timepoint as (ny, nx, 3) in um."""
    xy_um = metadata['xy_um_per_px']
    z_um = metadata['z_um_per_slice']
    return np.stack(
        [
            data['x_px'][row] * xy_um,
            data['y_px'][row] * xy_um,
            data['z_slice'][row] * z_um,
        ],
        axis=-1,
    )


def neighbour_stretch(positions: np.ndarray,
                      reference: np.ndarray,
                      axis: int) -> np.ndarray:
    """
    Distance to the next neighbour along axis, relative to the reference.

    axis=1 steps in x, axis=0 steps in y. The ratio belongs to the first point
    of each pair, so it is padded back onto the full lattice with NaN in the
    row or column that has no neighbour.
    """
    current = np.linalg.norm(np.diff(positions, axis=axis), axis=-1)
    initial = np.linalg.norm(np.diff(reference, axis=axis), axis=-1)
    padding = [(0, 0), (0, 0)]
    padding[axis] = (0, 1)
    return np.pad(current / initial, padding, constant_values=np.nan)


def lattice_extent(metadata: dict, shape: tuple[int, int]) -> tuple[float, ...]:
    """imshow extent in initial-lattice pixel coordinates, pixel-centred."""
    interval = metadata['grid_interval_px']
    x_origin, y_origin = metadata['grid_origin_px']
    n_y, n_x = shape
    half = interval / 2
    return (
        x_origin - half,
        x_origin + (n_x - 1) * interval + half,
        y_origin + (n_y - 1) * interval + half,
        y_origin - half,
    )


def colour_norm(fields: list[np.ndarray], colour_range: float | None) -> TwoSlopeNorm:
    if colour_range is None:
        deviations = np.abs(np.concatenate([f[np.isfinite(f)] for f in fields]) - 1)
        colour_range = float(np.percentile(deviations, 98)) if deviations.size else 0.5
        colour_range = max(colour_range, 1e-3)
    return TwoSlopeNorm(vmin=1 - colour_range, vcenter=1.0, vmax=1 + colour_range)


def plot_stretch(fields: dict[str, np.ndarray],
                 metadata: dict,
                 t: int,
                 out_path: str) -> None:
    norm = colour_norm(list(fields.values()), COLOR_RANGE)
    extent = lattice_extent(metadata, next(iter(fields.values())).shape)

    fig, axes = plt.subplots(1, len(fields), figsize=(11, 5))
    for ax, (label, field) in zip(np.atleast_1d(axes), fields.items()):
        image = ax.imshow(
            field,
            cmap=STRETCH_CMAP,
            norm=norm,
            extent=extent,
            origin='upper',
            interpolation='nearest',
        )
        ax.set_title(f"{label} neighbour, "
                     f"median {np.nanmedian(field):.3f}")
        ax.set_xlabel("x at t0 (px)")
        ax.set_ylabel("y at t0 (px)")

    colorbar = fig.colorbar(image, ax=np.atleast_1d(axes).tolist(), shrink=0.85)
    colorbar.set_label(f"relative length (t{t} / t{metadata['start_t']})")
    fig.suptitle(f"in-plane deformation, t{metadata['start_t']} -> t{t}, "
                 f"{metadata['grid_interval_px']} px lattice")
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {out_path}")


def save_csv(fields: dict[str, np.ndarray],
             data: dict[str, np.ndarray],
             out_path: str) -> None:
    n_y, n_x = next(iter(fields.values())).shape
    j, i = np.meshgrid(np.arange(n_x), np.arange(n_y))
    table = pd.DataFrame({
        "i": i.ravel(),
        "j": j.ravel(),
        "x0_px": data['x_px'][0].ravel(),
        "y0_px": data['y_px'][0].ravel(),
        "lambda_x": fields['x'].ravel(),
        "lambda_y": fields['y'].ravel(),
    })
    table.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(table)} rows)")


def main() -> None:
    data, metadata = load_trace(TRACE_PATH)
    t_index = data['t_index']
    rows = {int(t): i for i, t in enumerate(t_index)}

    directory = OUT_DIR if OUT_DIR is not None else os.path.dirname(TRACE_PATH)
    stem = os.path.basename(TRACE_PATH).removesuffix('.npz')
    reference = positions_um(data, metadata, rows[metadata['start_t']])

    for t in TIMEPOINTS:
        if t not in rows:
            raise ValueError(f"t={t} is not in the trace "
                             f"({t_index.min()}-{t_index.max()})")
        positions = positions_um(data, metadata, rows[t])
        fields = {
            "x": neighbour_stretch(positions, reference, axis=1),
            "y": neighbour_stretch(positions, reference, axis=0),
        }
        finite = np.isfinite(fields['x'])
        print(f"t={t}: {finite.sum()} of {finite.size} x-pairs measurable, "
              f"median x {np.nanmedian(fields['x']):.3f}, "
              f"median y {np.nanmedian(fields['y']):.3f}")

        plot_stretch(fields, metadata, t,
                     os.path.join(directory, f"{stem}-stretch-t{t}.png"))
        if SAVE_CSV:
            save_csv(fields, data,
                     os.path.join(directory, f"{stem}-stretch-t{t}.csv"))


if __name__ == "__main__":
    main()
