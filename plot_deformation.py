"""
Plots of the fields written by calc_deformation.py.

The scalar figure has three rows. The top row is principal stretch, lambda_min
and lambda_max. Under those, p_min and p_max are drawn separately: line
segments along the xy projection, coloured by their signed angle with the xy
plane. The bottom row is area and z height. Cumulative area is the area
ratio; incremental area is the area rate. Z is the traced surface height in
micrometres. A separate figure still draws both directions together.

Every mark sits on the initial lattice, or on the deformed lattice at that
frame. Segment length is fixed, or proportional to that direction's stretch,
strain, or rate.

Positions come from the trace npz, because the deformation file does not store
them. Marks are drawn in the current frame's pixel coordinates, y down, so a
nuclei max projection can sit underneath. On the initial lattice a scalar is
a square of the grid spacing, centred on the point. On the deformed lattice
that square is replaced by the cell around the point, so the heatmap shears
and stretches with the grid.

outputs, per selected frame and family (cumulative and/or incremental):
    {stem}-plot-{family}-scalars-{grid}-t{t}.png
    {stem}-plot-{family}-directions-t{t}.png
grid is initial or deformed, matching SCALAR_GRID.
"""

import json
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import tifffile as tiff
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
DEFORMATION_PATH = r"D:\Ruoheng_Li\20261031-actinlive_failed\PIVlab_-trace-t0-i10-deformation.npz"
TRACE_PATH = None  # None: DEFORMATION_PATH with "-deformation" removed
OUT_DIR = None  # None: alongside DEFORMATION_PATH

# Trace timepoints to plot, as in piv_trace_deformation.py. None: every frame.
TIMEPOINTS = None
STRIDE = 5  # direction glyphs only: keep points whose row and column are divisible by this
FAMILY = "both"  # "cumulative", "incremental", or "both"

# Greyscale (T, Y, X) or (Y, X) nuclei max projection. None: no background.
# e.g. r"D:\Ruoheng_Li\20261019-actin_live\MAX_1019-actinlive-e1-v-10x-nuclei-t49-t72.tif"
OVERLAY_TIF = r"D:\Ruoheng_Li\20261031-actinlive_failed\e2-d-10x-nuclei-maxproj.tif"
HEATMAP_ALPHA = 0.75  # heatmap opacity when an overlay is drawn

# Where every mark is centred: stretch, area, z, and principal directions,
# including the separate direction figure.
# "initial": the first frame's lattice, the same positions at every timepoint.
# "deformed": the lattice positions at that timepoint. Each scalar then fills
# the deformed cell around its point instead of a square.
SCALAR_GRID = "deformed"

# Half-width of the stretch colour scale, which is centred on 1.
# None: symmetric about 1, from the 2nd–98th percentile of the selected frames.
# Area and z use their own percentile scales and ignore this.
COLOR_RANGE = None

# None: every segment is GLYPH_LENGTH_PX long.
# Cumulative: "lambda", "strain", "E", "log_strain" (log of the stretch).
# Incremental: "lambda", "strain_rate", "GL_rate", "log_rate".
# log_strain is cumulative only, so it cannot be used with FAMILY "both".
LENGTH_BY = "lambda"
GLYPH_LENGTH_PX = 30.0  # full length, or the length of a value equal to LENGTH_REF
LENGTH_REF = 1.0
# ─────────────────────────────────────────────

# An xy projection shorter than this has no direction to draw.
MIN_IN_PLANE = 1e-8
DIRECTION_LW = 1.2

PREFIX = {"cumulative": "cum_", "incremental": "inc_"}

# (row label, min key, max key or None, colour-scale centre).
# The stretch pair is the top row. Direction length can still use LENGTH_CHOICES.
SCALAR_SPECS = {
    "cumulative": (
        ("lambda", "lambda_min", "lambda_max", 1.0),
    ),
    "incremental": (
        ("lambda", "lambda_min", "lambda_max", 1.0),
    ),
}

# (field key, panel title, colour-scale centre). Bottom-left panel.
AREA_SPECS = {
    "cumulative": ("area_ratio", "area ratio", 1.0),
    "incremental": ("area_rate", "area rate", 0.0),
}

COLORBAR_LABELS = {
    "lambda": "stretch",
    "area_ratio": "area ratio",
    "area_rate": "area rate (1/min)",
    "z": "z (um)",
}

LENGTH_CHOICES = {
    "cumulative": ("lambda", "strain", "E", "log_strain"),
    "incremental": ("lambda", "strain_rate", "GL_rate", "log_rate"),
}

# Grey, not the colormap's white, so a missing value cannot be read as the centre.
HEAT_CMAP = mpl.colormaps["RdBu"].with_extremes(bad="#bdbdbd")
# Absolute height, so a sequential scale rather than one centred on a reference.
Z_CMAP = mpl.colormaps["viridis"].with_extremes(bad="#bdbdbd")
# Saturated ends and a dark-gold centre, so an in-plane direction stays visible
# on white and on a greyscale micrograph. -90 is blue, +90 is red.
ANGLE_CMAP = LinearSegmentedColormap.from_list(
    "angle_xy",
    ["#2457c5", "#c47d00", "#c81e1e"],
)
ANGLE_NORM = Normalize(vmin=-90, vmax=90)


def frame_tag(t) -> str:
    """Timepoint text for titles and file names."""
    t_value = float(t)
    if t_value.is_integer():
        return str(int(t_value))
    return str(t_value)


def resolve_trace_path(deformation_path: str, trace_path: str | None) -> str:
    """Trace npz beside the deformation file, unless a path is given."""
    if trace_path:
        return trace_path
    filename = os.path.basename(deformation_path)
    suffix = "-deformation.npz"
    if not filename.endswith(suffix):
        raise ValueError(
            f"Cannot infer the trace path from {deformation_path}. Set TRACE_PATH."
        )
    return os.path.join(
        os.path.dirname(deformation_path),
        filename.removesuffix(suffix) + ".npz",
    )


def load_npz(path: str) -> dict[str, np.ndarray]:
    """Arrays copied out of a compressed npz so the file can close."""
    with np.load(path) as data:
        return {key: np.array(data[key]) for key in data.files}


def load_inputs(deformation_path: str,
                trace_path: str | None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Deformation fields, trace positions, and trace metadata, checked against each other."""
    fields = load_npz(deformation_path)
    required = (
        "t_index", "cum_lambda_min", "inc_lambda_min", "cum_p_max", "inc_p_max",
        "cum_area_ratio", "inc_area_rate",
    )
    missing = [key for key in required if key not in fields]
    if missing:
        raise ValueError(
            f"{deformation_path} is missing {missing}. "
            "Expected a calc_deformation.py npz."
        )
    trace_file = resolve_trace_path(deformation_path, trace_path)
    trace = load_npz(trace_file)
    for key in ("x_px", "y_px", "z_slice", "t_index", "meta_json"):
        if key not in trace:
            raise ValueError(f"{trace_file} is missing {key}")
    metadata = json.loads(str(trace["meta_json"]))
    if not np.allclose(fields["t_index"].astype(float), trace["t_index"].astype(float)):
        raise ValueError("deformation t_index does not match the trace")
    if fields["cum_lambda_min"].shape != trace["x_px"].shape:
        raise ValueError(
            f"trace positions {trace['x_px'].shape} do not match "
            f"deformation {fields['cum_lambda_min'].shape}"
        )
    if trace["y_px"].shape != trace["x_px"].shape:
        raise ValueError("trace x_px and y_px shapes differ")
    if trace["z_slice"].shape != trace["x_px"].shape:
        raise ValueError("trace z_slice and x_px shapes differ")
    return fields, trace, metadata


def selected_frames(t_index: np.ndarray,
                    timepoints) -> list[tuple[int, object]]:
    """(row, timepoint) pairs. timepoints None keeps every frame, in file order."""
    rows = {}
    for i, t in enumerate(np.asarray(t_index).tolist()):
        t_value = float(t)
        key = int(t_value) if t_value.is_integer() else t_value
        rows[key] = i
    if not rows:
        raise ValueError("the deformation file has no frames")
    if timepoints is None:
        return [(rows[key], key) for key in rows]
    chosen = []
    for t in timepoints:
        if t not in rows:
            raise ValueError(
                f"t={t} is not in the deformation ({min(rows)}-{max(rows)})"
            )
        chosen.append((rows[t], t))
    if not chosen:
        raise ValueError("TIMEPOINTS did not select any frames")
    return chosen


def subsample(frame: np.ndarray, stride: int) -> np.ndarray:
    """Every stride-th lattice point, starting at index 0 along both axes."""
    frame = np.asarray(frame)
    if frame.ndim == 2:
        return frame[::stride, ::stride]
    if frame.ndim == 3:
        return frame[::stride, ::stride, :]
    raise ValueError(f"expected a lattice frame, got shape {frame.shape}")


def elevation_deg(direction: np.ndarray) -> np.ndarray:
    """Signed angle with the xy plane, in degrees. 0 lies in the plane."""
    z = np.clip(np.asarray(direction, dtype=np.float64)[..., 2], -1.0, 1.0)
    return np.degrees(np.arcsin(z))


def xy_segments(x: np.ndarray,
                y: np.ndarray,
                direction: np.ndarray,
                length_px: float | np.ndarray,
                min_in_plane: float = MIN_IN_PLANE) -> tuple[np.ndarray, np.ndarray]:
    """Centred segments along the xy projection.

    length_px is the full length. Vertical directions, non-finite points, and
    lengths that are not positive are dropped. Returns segments (n, 2, 2) and
    the elevation in degrees of each kept point.
    """
    px = np.asarray(direction[..., 0], dtype=np.float64)
    py = np.asarray(direction[..., 1], dtype=np.float64)
    mag = np.hypot(px, py)
    length = np.broadcast_to(np.asarray(length_px, dtype=np.float64), x.shape)
    ok = (
        np.isfinite(x) & np.isfinite(y)
        & np.isfinite(direction).all(axis=-1)
        & np.isfinite(length)
        & (length > 0)
        & (mag > min_in_plane)
    )
    ux = px[ok] / mag[ok]
    uy = py[ok] / mag[ok]
    half = 0.5 * length[ok]
    cx = np.asarray(x, dtype=np.float64)[ok]
    cy = np.asarray(y, dtype=np.float64)[ok]
    start = np.stack([cx - half * ux, cy - half * uy], axis=1)
    end = np.stack([cx + half * ux, cy + half * uy], axis=1)
    segments = np.stack([start, end], axis=1)
    return segments, elevation_deg(direction)[ok]


def diverging_norm(values: np.ndarray,
                   center: float,
                   color_range: float | None) -> TwoSlopeNorm:
    """Symmetric limits about center. color_range is the half-width."""
    finite = values[np.isfinite(values)]
    if color_range is not None:
        half = float(color_range)
        if not half > 0:
            raise ValueError(f"COLOR_RANGE must be positive, got {color_range}")
    elif finite.size == 0:
        half = 0.5
    else:
        low, high = np.percentile(finite, [2, 98])
        half = max(abs(float(low) - center), abs(float(high) - center))
    half = max(half, 1e-3)
    return TwoSlopeNorm(vmin=center - half, vcenter=center, vmax=center + half)


def sequential_norm(values: np.ndarray) -> Normalize:
    """Limits from the 2nd–98th percentile. Empty data spans 0 to 1."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return Normalize(vmin=0.0, vmax=1.0)
    low, high = (float(v) for v in np.percentile(finite, [2, 98]))
    if high <= low:
        high = low + 1e-3
    return Normalize(vmin=low, vmax=high)


def colour_norms(fields: dict[str, np.ndarray],
                 family: str,
                 rows: list[int],
                 color_range: float | None) -> dict[str, TwoSlopeNorm]:
    """One shared scale per scalar, from the selected frames.

    COLOR_RANGE sets the stretch half-width. Area keeps its own percentile
    scale, centred on 1 for the ratio and on 0 for the rate.
    """
    prefix = PREFIX[family]
    norms = {}
    for label, key_min, key_max, center in SCALAR_SPECS[family]:
        parts = [fields[prefix + key_min][rows].ravel()]
        if key_max is not None:
            parts.append(fields[prefix + key_max][rows].ravel())
        norms[label] = diverging_norm(np.concatenate(parts), center, color_range)
    area_key, _, center = AREA_SPECS[family]
    norms[area_key] = diverging_norm(
        fields[prefix + area_key][rows].ravel(), center, None,
    )
    return norms


def direction_lengths(family: str,
                      frame: dict[str, np.ndarray],
                      length_by: str | None,
                      glyph_length: float,
                      length_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """Full segment lengths for p_min and p_max. Zeros and NaNs are not drawn."""
    shape = frame["p_min"].shape[:2]
    if length_by is None:
        fixed = np.full(shape, glyph_length, dtype=np.float64)
        return fixed, fixed.copy()
    if length_by not in LENGTH_CHOICES[family]:
        choices = ", ".join(LENGTH_CHOICES[family])
        raise ValueError(
            f"LENGTH_BY {length_by!r} is not a {family} metric. Choices: {choices}"
        )
    if not length_ref > 0:
        raise ValueError(f"LENGTH_REF must be positive, got {length_ref}")
    if length_by == "log_strain":
        with np.errstate(divide="ignore", invalid="ignore"):
            minor = np.log(frame["lambda_min"])
            major = np.log(frame["lambda_max"])
    else:
        minor = frame[f"{length_by}_min"]
        major = frame[f"{length_by}_max"]
    scale = float(glyph_length) / float(length_ref)
    return scale * np.abs(minor), scale * np.abs(major)


def slice_family(fields: dict[str, np.ndarray],
                 family: str,
                 row: int,
                 stride: int,
                 length_by: str | None = None) -> dict[str, np.ndarray]:
    """One frame of one family, thinned to the plotted lattice.

    Scalar keys come from SCALAR_SPECS and the area field. length_by pulls
    in the arrays that set direction-segment length when that metric is not
    already loaded.
    """
    prefix = PREFIX[family]
    keys = ["p_min", "p_max", AREA_SPECS[family][0]]
    for _, key_min, key_max, _ in SCALAR_SPECS[family]:
        keys.append(key_min)
        if key_max is not None:
            keys.append(key_max)
    if length_by not in (None, "log_strain"):
        for key in (f"{length_by}_min", f"{length_by}_max"):
            if key not in keys:
                keys.append(key)
    return {key: subsample(fields[prefix + key][row], stride) for key in keys}


def square_collection(x: np.ndarray,
                      y: np.ndarray,
                      values: np.ndarray,
                      side: float,
                      norm,
                      alpha: float,
                      cmap=HEAT_CMAP) -> PolyCollection | None:
    """One square per finite lattice point. Missing points are left out."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)
    if not np.any(ok):
        return None
    half = side / 2.0
    centers = np.stack([
        np.asarray(x, dtype=np.float64)[ok],
        np.asarray(y, dtype=np.float64)[ok],
    ], axis=1)
    corners = np.array([
        [-half, -half],
        [half, -half],
        [half, half],
        [-half, half],
    ])
    collection = PolyCollection(
        centers[:, None, :] + corners,
        cmap=cmap,
        norm=norm,
        alpha=alpha,
        edgecolors="none",
        zorder=1,
    )
    collection.set_array(np.asarray(values, dtype=np.float64)[ok])
    return collection


def _reflect_through(left: np.ndarray,
                     right: np.ndarray,
                     inner: np.ndarray) -> np.ndarray:
    """Point symmetric with inner about the midpoint of left and right.

    The result is NaN wherever any input is non-finite, so a missing node
    cannot invent a corner.
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    inner = np.asarray(inner, dtype=np.float64)
    ok = np.isfinite(left) & np.isfinite(right) & np.isfinite(inner)
    return np.where(ok, left + right - inner, np.nan)


def cell_corners(coord: np.ndarray) -> np.ndarray:
    """Corners of the cell around each node, shape (ny + 1, nx + 1).

    An interior corner is the mean of the four nodes around it. An edge
    corner is that mean reflected through the boundary, which keeps every
    node at the centre of its cell. A lattice smaller than 2 by 2, and any
    corner that needs a missing node, is left as NaN.
    """
    coord = np.asarray(coord, dtype=np.float64)
    if coord.ndim != 2:
        raise ValueError(f"expected a lattice frame, got shape {coord.shape}")
    ny, nx = coord.shape
    corners = np.full((ny + 1, nx + 1), np.nan, dtype=np.float64)
    if ny < 2 or nx < 2:
        return corners
    block = np.stack(
        (coord[:-1, :-1], coord[:-1, 1:], coord[1:, :-1], coord[1:, 1:]),
        axis=0,
    )
    finite = np.isfinite(block).all(axis=0)
    corners[1:-1, 1:-1] = np.where(finite, block.sum(axis=0) / 4.0, np.nan)
    corners[0, 1:-1] = _reflect_through(coord[0, :-1], coord[0, 1:], corners[1, 1:-1])
    corners[-1, 1:-1] = _reflect_through(
        coord[-1, :-1], coord[-1, 1:], corners[-2, 1:-1],
    )
    corners[1:-1, 0] = _reflect_through(coord[:-1, 0], coord[1:, 0], corners[1:-1, 1])
    corners[1:-1, -1] = _reflect_through(
        coord[:-1, -1], coord[1:, -1], corners[1:-1, -2],
    )
    corners[0, 0] = _reflect_through(coord[0, 0], coord[0, 0], corners[1, 1])
    corners[0, -1] = _reflect_through(coord[0, -1], coord[0, -1], corners[1, -2])
    corners[-1, 0] = _reflect_through(coord[-1, 0], coord[-1, 0], corners[-2, 1])
    corners[-1, -1] = _reflect_through(coord[-1, -1], coord[-1, -1], corners[-2, -2])
    return corners


def point_polygons(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(ny, nx, 4, 2) cell around each lattice point.

    Vertices run around the cell. A uniform lattice gives the square of the
    grid spacing centred on the point; a deformed lattice shears that cell
    with its neighbours. Vertices are NaN when a corner could not be placed.
    """
    cx = cell_corners(x)
    cy = cell_corners(y)
    xs = np.stack((cx[:-1, :-1], cx[:-1, 1:], cx[1:, 1:], cx[1:, :-1]), axis=-1)
    ys = np.stack((cy[:-1, :-1], cy[:-1, 1:], cy[1:, 1:], cy[1:, :-1]), axis=-1)
    polygons = np.stack((xs, ys), axis=-1)
    missing = ~np.isfinite(polygons).all(axis=(-2, -1))
    polygons[missing] = np.nan
    return polygons


def polygon_overhang(x: np.ndarray, y: np.ndarray) -> float:
    """How far a cell extends past the finite lattice points, in px."""
    polygons = point_polygons(x, y)
    finite_pts = np.isfinite(x) & np.isfinite(y)
    finite_poly = np.isfinite(polygons).all(axis=(-2, -1))
    if not np.any(finite_pts) or not np.any(finite_poly):
        return 0.0
    vx = polygons[..., 0][finite_poly]
    vy = polygons[..., 1][finite_poly]
    return float(max(
        np.min(x[finite_pts]) - np.min(vx),
        np.max(vx) - np.max(x[finite_pts]),
        np.min(y[finite_pts]) - np.min(vy),
        np.max(vy) - np.max(y[finite_pts]),
        0.0,
    ))


def polygon_collection(x: np.ndarray,
                       y: np.ndarray,
                       values: np.ndarray,
                       norm,
                       alpha: float,
                       cmap=HEAT_CMAP) -> PolyCollection | None:
    """One deformed cell per finite lattice point. Missing cells are left out."""
    polygons = point_polygons(x, y)
    ok = np.isfinite(values) & np.isfinite(polygons).all(axis=(-2, -1))
    if not np.any(ok):
        return None
    collection = PolyCollection(
        polygons[ok],
        cmap=cmap,
        norm=norm,
        alpha=alpha,
        edgecolors="none",
        zorder=1,
    )
    collection.set_array(np.asarray(values, dtype=np.float64)[ok])
    return collection


def frame_limits(x: np.ndarray, y: np.ndarray, pad: float) -> tuple[float, float, float, float]:
    """xlim and inverted ylim covering the finite lattice, with padding."""
    finite = np.isfinite(x) & np.isfinite(y)
    if not np.any(finite):
        return 0.0, 1.0, 1.0, 0.0
    return (
        float(np.min(x[finite]) - pad),
        float(np.max(x[finite]) + pad),
        float(np.max(y[finite]) + pad),
        float(np.min(y[finite]) - pad),
    )


def prepare_axes(ax, image: np.ndarray | None, x: np.ndarray, y: np.ndarray, pad: float) -> None:
    """Greyscale frame underneath, or pixel axes with y pointing down."""
    if image is not None:
        ax.imshow(image, cmap="gray", origin="upper", zorder=0)
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        # Grey, matching the colormap's missing colour, so a white centre
        # value still reads as a mark and a gap reads as missing.
        ax.set_facecolor("#bdbdbd")
        x0, x1, y0, y1 = frame_limits(x, y, pad)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
    ax.set_aspect("equal")
    ax.autoscale(False)


def panel_inches(image: np.ndarray | None) -> tuple[float, float]:
    """Size of one axes. Overlay frames keep their aspect, capped so a stack stays readable."""
    width = 5.5
    if image is None:
        return width, 5.0
    height, image_width = image.shape[:2]
    panel_h = width * height / max(image_width, 1)
    return width, float(min(max(panel_h, 3.0), 6.5))


def length_note(length_by: str | None) -> str:
    """How segment length is described in a title."""
    if length_by is None:
        return "fixed length"
    return f"length ∝ |{length_by}|"


def median_text(values: np.ndarray) -> str:
    median = np.nanmedian(values)
    if not np.isfinite(median):
        return "n/a"
    return f"{median:.3g}"


def scalar_panel(fig,
                 slot,
                 image: np.ndarray | None,
                 x: np.ndarray,
                 y: np.ndarray,
                 x_full: np.ndarray,
                 y_full: np.ndarray,
                 values: np.ndarray,
                 side: float,
                 pad: float,
                 norm,
                 cmap,
                 alpha: float,
                 title: str,
                 cbar_label: str,
                 polygons: bool) -> None:
    """One heatmap axes and its colourbar. values are drawn at (x, y)."""
    ax = fig.add_subplot(slot)
    prepare_axes(ax, image, x_full, y_full, pad)
    if polygons:
        collection = polygon_collection(x, y, values, norm, alpha, cmap)
    else:
        collection = square_collection(x, y, values, side, norm, alpha, cmap)
    if collection is not None:
        ax.add_collection(collection)
        mappable = collection
    else:
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
    ax.set_title(f"{title}, median {median_text(values)}")
    fig.colorbar(mappable, ax=ax, shrink=0.85, label=cbar_label)


def direction_panel(fig,
                    slot,
                    image: np.ndarray | None,
                    x: np.ndarray,
                    y: np.ndarray,
                    x_full: np.ndarray,
                    y_full: np.ndarray,
                    direction: np.ndarray,
                    lengths: np.ndarray,
                    linestyle: str,
                    pad: float,
                    title: str) -> None:
    """One principal direction, coloured by its angle with the xy plane."""
    ax = fig.add_subplot(slot)
    prepare_axes(ax, image, x_full, y_full, pad)
    segments, angles = xy_segments(x, y, direction, lengths)
    add_direction_lines(ax, segments, angles, linestyle)
    mappable = mpl.cm.ScalarMappable(norm=ANGLE_NORM, cmap=ANGLE_CMAP)
    mappable.set_array([])
    ax.set_title(title)
    fig.colorbar(mappable, ax=ax, shrink=0.85, label="angle with xy plane (deg)")


def plot_scalars(frame: dict[str, np.ndarray],
                 norms: dict[str, TwoSlopeNorm],
                 family: str,
                 t,
                 x: np.ndarray,
                 y: np.ndarray,
                 x_full: np.ndarray,
                 y_full: np.ndarray,
                 z: np.ndarray,
                 z_norm: Normalize,
                 side: float,
                 stride: int,
                 length_by: str | None,
                 glyph_length: float,
                 length_ref: float,
                 image: np.ndarray | None,
                 grid_label: str,
                 polygons: bool,
                 out_path: str) -> None:
    """Stretch, separate principal directions, area, and z, on the chosen lattice."""
    label, key_min, key_max, _ = SCALAR_SPECS[family][0]
    area_key, area_title, _ = AREA_SPECS[family]
    panel_w, panel_h = panel_inches(image)
    fig = plt.figure(
        figsize=(panel_w * 2 + 2.6, panel_h * 3 + 0.9),
        layout="constrained",
    )
    grid = fig.add_gridspec(3, 2)
    alpha = HEATMAP_ALPHA if image is not None else 1.0
    panels = (
        (grid[0, 0], frame[key_min], norms[label], HEAT_CMAP, f"{label} min", COLORBAR_LABELS[label]),
        (grid[0, 1], frame[key_max], norms[label], HEAT_CMAP, f"{label} max", COLORBAR_LABELS[label]),
        (grid[2, 0], frame[area_key], norms[area_key], HEAT_CMAP, area_title, COLORBAR_LABELS[area_key]),
        (grid[2, 1], z, z_norm, Z_CMAP, "z", COLORBAR_LABELS["z"]),
    )
    dir_frame = {key: subsample(value, stride) for key, value in frame.items()}
    length_min, length_max = direction_lengths(
        family, dir_frame, length_by, glyph_length, length_ref,
    )
    reach = np.concatenate([length_min.ravel(), length_max.ravel()])
    finite_reach = reach[np.isfinite(reach)]
    glyph_pad = 0.5 * float(np.max(finite_reach)) + 2.0 if finite_reach.size else glyph_length
    pad = max(side, glyph_pad)
    if polygons:
        pad = max(pad, polygon_overhang(x, y) + 2.0)
    for slot, values, norm, cmap, title, cbar_label in panels:
        scalar_panel(
            fig, slot, image, x, y, x_full, y_full, values, side, pad,
            norm, cmap, alpha, title, cbar_label, polygons,
        )
    note = f"stride {stride}, {length_note(length_by)}"
    dir_x = subsample(x, stride)
    dir_y = subsample(y, stride)
    direction_panel(
        fig, grid[1, 0], image, dir_x, dir_y, x_full, y_full,
        dir_frame["p_min"], length_min, "dashed", pad, f"min direction, {note}",
    )
    direction_panel(
        fig, grid[1, 1], image, dir_x, dir_y, x_full, y_full,
        dir_frame["p_max"], length_max, "solid", pad, f"max direction, {note}",
    )
    fig.suptitle(f"{family} scalars, t={frame_tag(t)}, {grid_label}")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def add_direction_lines(ax,
                        segments: np.ndarray,
                        angles: np.ndarray,
                        linestyle: str) -> LineCollection | None:
    if segments.shape[0] == 0:
        return None
    # Dark stroke under the coloured dash, so a pale angle still reads on
    # white and on bright nuclei.
    ax.add_collection(LineCollection(
        segments,
        colors="#1a1a1a",
        linewidths=DIRECTION_LW + 1.1,
        linestyles=linestyle,
        zorder=2,
        capstyle="round",
    ))
    lines = LineCollection(
        segments,
        cmap=ANGLE_CMAP,
        norm=ANGLE_NORM,
        linewidths=DIRECTION_LW,
        linestyles=linestyle,
        zorder=3,
        capstyle="round",
    )
    lines.set_array(angles)
    ax.add_collection(lines)
    return lines


def plot_directions(frame: dict[str, np.ndarray],
                    family: str,
                    t,
                    x: np.ndarray,
                    y: np.ndarray,
                    x_full: np.ndarray,
                    y_full: np.ndarray,
                    stride: int,
                    image: np.ndarray | None,
                    length_by: str | None,
                    glyph_length: float,
                    length_ref: float,
                    grid_label: str,
                    out_path: str) -> None:
    """p_max solid and p_min dashed, coloured by the angle with the xy plane."""
    panel_w, panel_h = panel_inches(image)
    fig, ax = plt.subplots(figsize=(panel_w + 1.4, panel_h + 0.4), layout="constrained")
    length_min, length_max = direction_lengths(
        family, frame, length_by, glyph_length, length_ref,
    )
    reach = np.concatenate([length_min.ravel(), length_max.ravel()])
    finite_reach = reach[np.isfinite(reach)]
    pad = 0.5 * float(np.max(finite_reach)) + 2.0 if finite_reach.size else glyph_length
    prepare_axes(ax, image, x_full, y_full, pad)

    segments_max, angles_max = xy_segments(x, y, frame["p_max"], length_max)
    segments_min, angles_min = xy_segments(x, y, frame["p_min"], length_min)
    add_direction_lines(ax, segments_max, angles_max, "solid")
    add_direction_lines(ax, segments_min, angles_min, "dashed")

    mappable = mpl.cm.ScalarMappable(norm=ANGLE_NORM, cmap=ANGLE_CMAP)
    mappable.set_array([])
    fig.colorbar(mappable, ax=ax, shrink=0.85, label="angle with xy plane (deg)")
    fig.legend(
        handles=[
            Line2D([0], [0], color="#333333", lw=DIRECTION_LW, label="max"),
            Line2D([0], [0], color="#333333", lw=DIRECTION_LW, ls="--", label="min"),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    ax.set_title(
        f"{family} principal directions, t={frame_tag(t)}, "
        f"{grid_label}, stride {stride}, {length_note(length_by)}"
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def overlay_reader(path: str | None):
    """Return a function that loads the greyscale frame at a trace timepoint."""
    if not path:
        return lambda t: None
    with tiff.TiffFile(path) as handle:
        shape = tuple(handle.series[0].shape)
    if len(shape) == 2:
        image = np.asarray(tiff.imread(path))
        if image.ndim != 2:
            raise ValueError(f"{path}: expected a (Y, X) image, got shape {image.shape}")
        return lambda t: image
    if len(shape) == 3:
        n_t = shape[0]

        def read(t):
            index = int(t)
            if index < 0 or index >= n_t:
                raise ValueError(
                    f"{path}: timepoint t={index} is outside the {n_t}-frame stack"
                )
            frame = np.asarray(tiff.imread(path, key=index))
            if frame.ndim != 2:
                raise ValueError(
                    f"{path}: frame t={index} has shape {frame.shape}, expected (Y, X)"
                )
            return frame

        return read
    raise ValueError(f"{path}: expected a (T, Y, X) or (Y, X) image, got shape {shape}")


def output_png(directory: str,
                stem: str,
                family: str,
                kind: str,
                t,
                grid: str | None = None) -> str:
    """PNG path. grid is written into scalar names: initial or deformed."""
    grid_part = f"-{grid}" if grid else ""
    return os.path.join(
        directory, f"{stem}-plot-{family}-{kind}{grid_part}-t{frame_tag(t)}.png",
    )


def families_to_plot(family: str) -> tuple[str, ...]:
    if family == "both":
        return ("cumulative", "incremental")
    if family in PREFIX:
        return (family,)
    raise ValueError("FAMILY must be 'cumulative', 'incremental', or 'both'")


def check_config(families: tuple[str, ...]) -> int:
    """Reject a config that would draw nothing or name a metric the family lacks."""
    stride = int(STRIDE)
    if stride != STRIDE or stride < 1:
        raise ValueError(f"STRIDE must be a positive integer, got {STRIDE}")
    if not GLYPH_LENGTH_PX > 0:
        raise ValueError(f"GLYPH_LENGTH_PX must be positive, got {GLYPH_LENGTH_PX}")
    if not 0 < HEATMAP_ALPHA <= 1:
        raise ValueError(f"HEATMAP_ALPHA must be in (0, 1], got {HEATMAP_ALPHA}")
    if SCALAR_GRID not in ("initial", "deformed"):
        raise ValueError(
            f"SCALAR_GRID must be 'initial' or 'deformed', got {SCALAR_GRID!r}"
        )
    if LENGTH_BY is not None:
        if not LENGTH_REF > 0:
            raise ValueError(f"LENGTH_REF must be positive, got {LENGTH_REF}")
        for family in families:
            if LENGTH_BY not in LENGTH_CHOICES[family]:
                choices = ", ".join(LENGTH_CHOICES[family])
                raise ValueError(
                    f"LENGTH_BY {LENGTH_BY!r} is not a {family} metric. "
                    f"Choices: {choices}"
                )
    return stride


def main() -> None:
    families = families_to_plot(FAMILY)
    stride = check_config(families)
    fields, trace, metadata = load_inputs(DEFORMATION_PATH, TRACE_PATH)
    interval = float(metadata["grid_interval_px"])
    if not interval > 0:
        raise ValueError(f"grid_interval_px must be positive, got {interval}")
    frames = selected_frames(fields["t_index"], TIMEPOINTS)
    frame_rows = [row for row, _ in frames]
    norms = {
        family: colour_norms(fields, family, frame_rows, COLOR_RANGE)
        for family in families
    }
    z_um = float(metadata["z_um_per_slice"])
    if not z_um > 0:
        raise ValueError(f"z_um_per_slice must be positive, got {z_um}")
    z_norm = sequential_norm(
        np.asarray(trace["z_slice"][frame_rows], dtype=np.float64) * z_um
    )
    directory = OUT_DIR if OUT_DIR is not None else os.path.dirname(DEFORMATION_PATH)
    os.makedirs(directory, exist_ok=True)
    stem = os.path.basename(DEFORMATION_PATH).removesuffix(".npz")
    read_overlay = overlay_reader(OVERLAY_TIF)
    grid_label = "initial grid" if SCALAR_GRID == "initial" else "deformed grid"
    x_initial = trace["x_px"][0]
    y_initial = trace["y_px"][0]
    print(
        f"Plotting {len(frames)} frames, direction stride {stride}, "
        f"family {FAMILY}, on the {grid_label}"
    )

    for row, t in frames:
        image = read_overlay(t)
        x_full = trace["x_px"][row]
        y_full = trace["y_px"][row]
        if SCALAR_GRID == "initial":
            x_scalar, y_scalar = x_initial, y_initial
        else:
            x_scalar, y_scalar = x_full, y_full
        z_frame = np.asarray(trace["z_slice"][row], dtype=np.float64) * z_um
        for family in families:
            plot_scalars(
                slice_family(fields, family, row, 1, LENGTH_BY),
                norms[family], family, t, x_scalar, y_scalar, x_scalar, y_scalar,
                z_frame, z_norm, interval, stride, LENGTH_BY, GLYPH_LENGTH_PX, LENGTH_REF,
                image, grid_label, SCALAR_GRID == "deformed",
                output_png(directory, stem, family, "scalars", t, SCALAR_GRID),
            )
            plot_directions(
                slice_family(fields, family, row, stride, LENGTH_BY),
                family, t,
                subsample(x_scalar, stride), subsample(y_scalar, stride),
                x_scalar, y_scalar,
                stride, image, LENGTH_BY, GLYPH_LENGTH_PX, LENGTH_REF, grid_label,
                output_png(directory, stem, family, "directions", t),
            )


def _assert_close(actual: np.ndarray, expected: float | np.ndarray, label: str) -> None:
    if not np.allclose(actual, expected, atol=1e-8, equal_nan=True):
        raise AssertionError(f"{label}: {actual} != {expected}")


def geometry_check() -> None:
    """Elevation, centred xy segments, stride indexing, and deformed cells."""
    _assert_close(elevation_deg(np.array([1.0, 0.0, 0.0])), 0.0, "in-plane angle")
    _assert_close(elevation_deg(np.array([0.0, 0.0, 1.0])), 90.0, "up angle")
    _assert_close(elevation_deg(np.array([0.0, 0.0, -1.0])), -90.0, "down angle")
    tilted = np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5)])
    _assert_close(elevation_deg(tilted), 45.0, "tilted angle")

    x = np.array([[10.0, np.nan]])
    y = np.array([[20.0, 5.0]])
    direction = np.zeros((1, 2, 3))
    direction[0, 0] = (1.0, 0.0, 0.0)
    direction[0, 1] = (1.0, 0.0, 0.0)
    segments, angles = xy_segments(x, y, direction, 6.0)
    if segments.shape != (1, 2, 2):
        raise AssertionError(f"a missing position should be dropped, got {segments.shape}")
    _assert_close(segments[0, 0], np.array([7.0, 20.0]), "segment start")
    _assert_close(segments[0, 1], np.array([13.0, 20.0]), "segment end")
    _assert_close(angles, np.array([0.0]), "segment angle")

    diagonal = np.array([[[0.6, 0.8, 0.0]]])
    segments, angles = xy_segments(np.array([[10.0]]), np.array([[20.0]]), diagonal, 10.0)
    _assert_close(segments[0, 0], np.array([7.0, 16.0]), "diagonal start")
    _assert_close(segments[0, 1], np.array([13.0, 24.0]), "diagonal end")
    _assert_close(angles, np.array([0.0]), "diagonal angle")

    vertical = np.array([[[0.0, 0.0, 1.0]]])
    segments, _ = xy_segments(np.array([[10.0]]), np.array([[20.0]]), vertical, 6.0)
    if segments.shape[0] != 0:
        raise AssertionError("a vertical direction should not be drawn")
    segments, _ = xy_segments(
        np.array([[10.0]]), np.array([[20.0]]),
        np.array([[[1.0, 0.0, 0.0]]]), 0.0,
    )
    if segments.shape[0] != 0:
        raise AssertionError("a zero length should not be drawn")

    grid = np.arange(25).reshape(5, 5)
    sub = subsample(grid, 2)
    expected = grid[::2, ::2]
    if sub.shape != (3, 3) or not np.array_equal(sub, expected):
        raise AssertionError(f"stride indexing: {sub}")
    vectors = np.zeros((5, 5, 3))
    vectors[..., 0] = grid
    sub_v = subsample(vectors, 2)
    if sub_v.shape != (3, 3, 3) or not np.array_equal(sub_v[..., 0], expected):
        raise AssertionError("stride should apply to direction frames")

    def centred_square(cx: float, cy: float, side: float) -> np.ndarray:
        half = side / 2.0
        return np.array([
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx + half, cy + half],
            [cx - half, cy + half],
        ])

    x, y = np.meshgrid(np.array([0.0, 10.0, 20.0]), np.array([0.0, 10.0, 20.0]))
    polys = point_polygons(x, y)
    _assert_close(polys[0, 0], centred_square(0.0, 0.0, 10.0), "corner cell")
    _assert_close(polys[1, 1], centred_square(10.0, 10.0, 10.0), "interior cell")
    _assert_close(polys[2, 2], centred_square(20.0, 20.0, 10.0), "far cell")
    if abs(polygon_overhang(x, y) - 5.0) > 1e-8:
        raise AssertionError(f"uniform overhang: {polygon_overhang(x, y)}")

    sheared_x = np.array([[0.0, 10.0], [2.0, 12.0]])
    sheared_y = np.array([[0.0, 0.0], [10.0, 10.0]])
    sheared = point_polygons(sheared_x, sheared_y)
    _assert_close(
        sheared[0, 0],
        np.array([[-6.0, -5.0], [4.0, -5.0], [6.0, 5.0], [-4.0, 5.0]]),
        "sheared cell",
    )
    _assert_close(
        sheared.mean(axis=-2),
        np.stack((sheared_x, sheared_y), axis=-1),
        "cell centre",
    )

    x_gap = np.array(x, copy=True)
    x_gap[0, 0] = np.nan
    gapped = point_polygons(x_gap, y)
    if np.isfinite(gapped[0, 0]).any() or np.isfinite(gapped[0, 1]).any():
        raise AssertionError("a missing node should drop the cells that use it")
    if not np.isfinite(gapped[0, 2]).all():
        raise AssertionError("a cell away from the gap should still be drawn")

    values = np.arange(9, dtype=np.float64).reshape(3, 3)
    values[1, 1] = np.nan
    collection = polygon_collection(x, y, values, Normalize(vmin=0.0, vmax=8.0), 1.0)
    if collection is None or collection.get_array().shape != (8,):
        raise AssertionError("a missing value should drop only its own cell")
    kept = np.sort(collection.get_array())
    _assert_close(kept, np.array([0, 1, 2, 3, 5, 6, 7, 8], dtype=np.float64), "kept values")

    print("geometry check passed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        geometry_check()
    else:
        main()
