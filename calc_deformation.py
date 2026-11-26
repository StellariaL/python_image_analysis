"""
Surface deformation of a lattice traced by piv_forward_trace.py.

Positions are converted from pixels and z slices to micrometres, then the
surface metric g is built on the material grid. Axis 0 is time, axis 1 is the
material Y index, and axis 2 is the material X index. Derivatives run along
those index axes, using the initial lattice spacing, not the deformed spacing.

Cumulative fields use the first frame as the reference and line up with the
trace time index. Frame 0 is the identity. Incremental fields use the previous
frame and are stored on the arrival frame, so index 0 is empty.

Stretches, strains, and area_ratio are dimensionless. Strain rates and
area_rate are per minute. Principal directions are unit vectors in the
reference tangent plane, in the same (x, y, z) coordinates as the positions.

outputs:
    {trace stem}-deformation.npz
        g (n_t, ny, nx, 2, 2), dimensionless. Parameter spacing and positions
        are both in um, so the metric entries are length ratios.
        lost, unsupported, not_pd, each (n_t, ny, nx) bool.
        cum_lambda_min, cum_lambda_max, cum_strain_min, cum_strain_max,
        cum_E_min, cum_E_max, cum_area_ratio, each (n_t, ny, nx).
        cum_p_min, cum_p_max, each (n_t, ny, nx, 3).
        inc_lambda_min, inc_lambda_max, inc_strain_rate_min, inc_strain_rate_max,
        inc_GL_rate_min, inc_GL_rate_max, inc_log_rate_min, inc_log_rate_max,
        inc_area_rate, each (n_t, ny, nx).
        inc_p_min, inc_p_max, each (n_t, ny, nx, 3).
        cum_directions_blanked, inc_directions_blanked, each (n_t, ny, nx) bool.
        t_index, and report_json with the per-frame defect counts.
"""

import json
import os
import sys

import numpy as np

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
TRACE_PATH = r"D:\Ruoheng_Li\20261031-actinlive_failed\PIVlab_-trace-t0-i10.npz"
OUT_DIR = None  # None: alongside TRACE_PATH

# Minutes between timepoints. None reads frame_dt_min from the trace metadata.
FRAME_DT_MIN = 5
G_EIG_MIN = 1e-8  # smallest metric eigenvalue still treated as positive
STRETCH_RATIO_TOL = 1e-3  # directions blanked when lambda_max/lambda_min is closer
# ─────────────────────────────────────────────


def resolve_frame_dt(metadata: dict) -> float:
    """Minutes per timepoint index, from the config override or the trace."""
    if FRAME_DT_MIN is not None:
        dt = float(FRAME_DT_MIN)
    elif metadata.get("frame_dt_min") is not None:
        dt = float(metadata["frame_dt_min"])
    else:
        raise ValueError(
            "No frame duration: set FRAME_DT_MIN, or re-trace with "
            "frame_dt_min stored in the trace metadata"
        )
    if not dt > 0:
        raise ValueError(f"Frame duration must be positive minutes, got {dt}")
    return dt


def positions_um(x_px: np.ndarray,
                 y_px: np.ndarray,
                 z_slice: np.ndarray,
                 metadata: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace coordinates converted to micrometres. Missing points stay NaN."""
    xy_um = float(metadata["xy_um_per_px"])
    z_um = float(metadata["z_um_per_slice"])
    if not xy_um > 0 or not z_um > 0:
        raise ValueError(f"Voxel scales must be positive, got xy {xy_um}, z {z_um}")
    return (
        np.asarray(x_px, dtype=np.float64) * xy_um,
        np.asarray(y_px, dtype=np.float64) * xy_um,
        np.asarray(z_slice, dtype=np.float64) * z_um,
    )


def material_spacing(x_px: np.ndarray,
                     y_px: np.ndarray,
                     metadata: dict) -> tuple[float, float]:
    """Initial lattice spacing in micrometres, after checking it is uniform."""
    interval = float(metadata["grid_interval_px"])
    xy_um = float(metadata["xy_um_per_px"])
    if not interval > 0 or not xy_um > 0:
        raise ValueError(
            f"Grid interval and xy scale must be positive, got {interval}, {xy_um}"
        )
    x0 = np.asarray(x_px[0], dtype=np.float64)
    y0 = np.asarray(y_px[0], dtype=np.float64)
    finite = np.isfinite(x0) & np.isfinite(y0)

    def _check(step: np.ndarray, pairs: np.ndarray, expected: float, label: str) -> None:
        if not pairs.any():
            raise ValueError(f"Initial frame has no finite {label} neighbour pairs")
        deviation = np.max(np.abs(step[pairs] - expected))
        if deviation > 1e-3:
            raise ValueError(
                f"Initial {label} spacing is not {expected} px "
                f"(max deviation {deviation})"
            )

    _check(np.diff(x0, axis=1), finite[:, 1:] & finite[:, :-1], interval, "x")
    _check(np.diff(y0, axis=0), finite[1:, :] & finite[:-1, :], interval, "y")
    _check(np.diff(x0, axis=0), finite[1:, :] & finite[:-1, :], 0.0, "x along y")
    _check(np.diff(y0, axis=1), finite[:, 1:] & finite[:, :-1], 0.0, "y along x")
    spacing = interval * xy_um
    return spacing, spacing


def step_minutes(t_index: np.ndarray, frame_dt: float) -> np.ndarray:
    """Duration of each step t_index[i] -> t_index[i+1], in minutes."""
    t = np.asarray(t_index, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("t_index needs at least two timepoints")
    steps = np.diff(t)
    if np.any(steps <= 0):
        raise ValueError(f"t_index must be strictly increasing, got {t.tolist()}")
    return steps * frame_dt


def surface_metric(x: np.ndarray,
                   y: np.ndarray,
                   z: np.ndarray,
                   dy: float,
                   dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Tangent matrix A (n_t, ny, nx, 3, 2) and metric g = A^T A."""
    x_y, x_x = np.gradient(x, dy, dx, axis=(1, 2))
    y_y, y_x = np.gradient(y, dy, dx, axis=(1, 2))
    z_y, z_x = np.gradient(z, dy, dx, axis=(1, 2))
    tangents = np.zeros(x.shape + (3, 2), dtype=np.float64)
    tangents[..., 0, 0] = x_x
    tangents[..., 0, 1] = x_y
    tangents[..., 1, 0] = y_x
    tangents[..., 1, 1] = y_y
    tangents[..., 2, 0] = z_x
    tangents[..., 2, 1] = z_y
    metric = tangents.swapaxes(-1, -2) @ tangents
    return tangents, metric


def classify_metric(x: np.ndarray,
                    y: np.ndarray,
                    z: np.ndarray,
                    tangents: np.ndarray,
                    metric: np.ndarray,
                    eig_min: float) -> tuple[np.ndarray, ...]:
    """Lost, unsupported, and non-positive-definite masks, plus the usable set.

    A lost point is blanked in the metric so a stencil that skipped the point
    itself cannot leave a finite g there. The three defect masks do not overlap.
    """
    lost = ~(np.isfinite(x) & np.isfinite(y) & np.isfinite(z))
    tangents = np.array(tangents, copy=True)
    metric = np.array(metric, copy=True)
    tangents[lost] = np.nan
    metric[lost] = np.nan

    finite = np.isfinite(metric).all(axis=(-2, -1))
    eigenvalues = np.full(metric.shape[:-2] + (2,), np.nan)
    if finite.any():
        eigenvalues[finite] = np.linalg.eigvalsh(metric[finite])
    not_pd = finite & (eigenvalues[..., 0] <= eig_min)
    unsupported = ~lost & ~finite
    usable = finite & ~not_pd
    return lost, unsupported, not_pd, usable, tangents, metric


def orient_directions(directions: np.ndarray) -> np.ndarray:
    """Flip each vector so its larger in-plane component is positive.

    A vector with no in-plane part is flipped so its z component is positive.
    """
    in_plane = directions[..., :2]
    dominant = np.argmax(np.abs(in_plane), axis=-1)
    component = np.take_along_axis(in_plane, dominant[..., None], axis=-1)[..., 0]
    magnitude = np.max(np.abs(in_plane), axis=-1)
    sign_source = np.where(magnitude > 0, component, directions[..., 2])
    oriented = np.array(directions, copy=True)
    oriented[sign_source < 0] *= -1
    return oriented


def principal_pair(g_ref: np.ndarray,
                   g_cur: np.ndarray,
                   tangents_ref: np.ndarray,
                   valid: np.ndarray,
                   ratio_tol: float) -> tuple[np.ndarray, ...]:
    """Principal stretches and reference-plane directions for one comparison.

    Invalid points, and points whose stretches agree within ratio_tol, come
    back as NaN directions. The stretch scalars are NaN wherever `valid` is
    false. The last return is the mask of valid points whose directions were
    blanked because the two stretches match.
    """
    eye = np.eye(2)
    reference = np.where(valid[..., None, None], g_ref, eye)
    current = np.where(valid[..., None, None], g_cur, eye)
    tangents = np.where(valid[..., None, None], tangents_ref, 0.0)

    eigenvalues, eigenvectors = np.linalg.eigh(reference)
    scale = np.where(valid[..., None], eigenvalues, 1.0)
    inverse_sqrt = (
        eigenvectors
        @ (eye * scale[..., None, :] ** -0.5)
        @ eigenvectors.swapaxes(-1, -2)
    )
    pulled = inverse_sqrt @ current @ inverse_sqrt
    stretch_sq, stretch_axes = np.linalg.eigh(pulled)
    stretches = np.sqrt(np.maximum(stretch_sq, 0.0))
    lambda_min = stretches[..., 0]
    lambda_max = stretches[..., 1]

    directions = tangents @ (inverse_sqrt @ stretch_axes)
    p_min = orient_directions(directions[..., :, 0])
    p_max = orient_directions(directions[..., :, 1])

    finite = valid & np.isfinite(lambda_min) & (stretch_sq[..., 0] > 0)
    ratio = np.ones_like(lambda_min)
    np.divide(lambda_max, lambda_min, out=ratio, where=finite)
    defined = finite & (ratio > 1.0 + ratio_tol)
    blanked = finite & ~defined

    lambda_min = np.where(finite, lambda_min, np.nan)
    lambda_max = np.where(finite, lambda_max, np.nan)
    p_min = np.where(defined[..., None], p_min, np.nan)
    p_max = np.where(defined[..., None], p_max, np.nan)
    return lambda_min, lambda_max, p_min, p_max, blanked


def cumulative_fields(metric: np.ndarray,
                      tangents: np.ndarray,
                      usable: np.ndarray,
                      ratio_tol: float) -> dict[str, np.ndarray]:
    """Deformation of every frame relative to frame 0."""
    valid = usable & usable[0]
    lambda_min, lambda_max, p_min, p_max, blanked = principal_pair(
        np.broadcast_to(metric[0], metric.shape),
        metric,
        np.broadcast_to(tangents[0], tangents.shape),
        valid,
        ratio_tol,
    )
    return {
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "strain_min": lambda_min - 1,
        "strain_max": lambda_max - 1,
        "E_min": 0.5 * (lambda_min**2 - 1),
        "E_max": 0.5 * (lambda_max**2 - 1),
        "p_min": p_min,
        "p_max": p_max,
        "area_ratio": lambda_min * lambda_max,
        "directions_blanked": blanked,
    }


def _pad_arrival(step: np.ndarray, fill: float) -> np.ndarray:
    """Place step results on the arrival frame, leaving frame 0 empty."""
    full = np.full((step.shape[0] + 1, *step.shape[1:]), fill, dtype=np.float64)
    full[1:] = step
    return full


def incremental_fields(metric: np.ndarray,
                       tangents: np.ndarray,
                       usable: np.ndarray,
                       step_dt: np.ndarray,
                       ratio_tol: float) -> dict[str, np.ndarray]:
    """Deformation of each frame relative to the previous one, per minute."""
    valid = usable[:-1] & usable[1:]
    lambda_min, lambda_max, p_min, p_max, blanked = principal_pair(
        metric[:-1], metric[1:], tangents[:-1], valid, ratio_tol,
    )
    dt = step_dt[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_min = np.log(lambda_min)
        log_max = np.log(lambda_max)
    blanked_full = np.zeros((usable.shape[0], *blanked.shape[1:]), dtype=bool)
    blanked_full[1:] = blanked
    return {
        "lambda_min": _pad_arrival(lambda_min, np.nan),
        "lambda_max": _pad_arrival(lambda_max, np.nan),
        "strain_rate_min": _pad_arrival((lambda_min - 1) / dt, np.nan),
        "strain_rate_max": _pad_arrival((lambda_max - 1) / dt, np.nan),
        "GL_rate_min": _pad_arrival((lambda_min**2 - 1) / (2 * dt), np.nan),
        "GL_rate_max": _pad_arrival((lambda_max**2 - 1) / (2 * dt), np.nan),
        "log_rate_min": _pad_arrival(log_min / dt, np.nan),
        "log_rate_max": _pad_arrival(log_max / dt, np.nan),
        "p_min": _pad_arrival(p_min, np.nan),
        "p_max": _pad_arrival(p_max, np.nan),
        "area_rate": _pad_arrival((log_min + log_max) / dt, np.nan),
        "directions_blanked": blanked_full,
    }


def deformation_fields(x: np.ndarray,
                       y: np.ndarray,
                       z: np.ndarray,
                       dx: float,
                       dy: float,
                       t_index: np.ndarray,
                       frame_dt: float,
                       eig_min: float = G_EIG_MIN,
                       ratio_tol: float = STRETCH_RATIO_TOL) -> dict:
    """Metrics, defect masks, and the per-frame report for one converted trace."""
    if x.ndim != 3 or x.shape != y.shape or x.shape != z.shape:
        raise ValueError(f"x, y, z must share shape (time, y, x), got {x.shape}")
    if x.shape[1] < 2 or x.shape[2] < 2:
        raise ValueError("The lattice needs at least 2 points along x and y")
    minutes = step_minutes(t_index, frame_dt)
    tangents, metric = surface_metric(x, y, z, dy, dx)
    lost, unsupported, not_pd, usable, tangents, metric = classify_metric(
        x, y, z, tangents, metric, eig_min,
    )
    cumulative = cumulative_fields(metric, tangents, usable, ratio_tol)
    incremental = incremental_fields(metric, tangents, usable, minutes, ratio_tol)
    return {
        "g": metric,
        "lost": lost,
        "unsupported": unsupported,
        "not_pd": not_pd,
        "usable": usable,
        "cumulative": cumulative,
        "incremental": incremental,
        "report": build_report(
            t_index, lost, unsupported, not_pd, cumulative, incremental,
            frame_dt, dx, eig_min, ratio_tol,
        ),
    }


def build_report(t_index: np.ndarray,
                 lost: np.ndarray,
                 unsupported: np.ndarray,
                 not_pd: np.ndarray,
                 cumulative: dict[str, np.ndarray],
                 incremental: dict[str, np.ndarray],
                 frame_dt: float,
                 spacing_um: float,
                 eig_min: float,
                 ratio_tol: float) -> dict:
    """Per-frame defect counts and the units of the saved fields."""
    n_points = int(np.prod(lost.shape[1:]))
    lost_n = lost.reshape(lost.shape[0], -1).sum(axis=1)
    unsupported_n = unsupported.reshape(unsupported.shape[0], -1).sum(axis=1)
    not_pd_n = not_pd.reshape(not_pd.shape[0], -1).sum(axis=1)
    cum_blank = cumulative["directions_blanked"].reshape(lost.shape[0], -1).sum(axis=1)
    inc_blank = incremental["directions_blanked"].reshape(lost.shape[0], -1).sum(axis=1)
    frames = []
    for i, t in enumerate(np.asarray(t_index)):
        t_value = float(t)
        if t_value.is_integer():
            t_value = int(t_value)
        frames.append({
            "t": t_value,
            "lost": int(lost_n[i]),
            "lost_fraction": float(lost_n[i] / n_points),
            "unsupported": int(unsupported_n[i]),
            "unsupported_fraction": float(unsupported_n[i] / n_points),
            "not_pd": int(not_pd_n[i]),
            "not_pd_fraction": float(not_pd_n[i] / n_points),
            "cumulative_directions_blanked": int(cum_blank[i]),
            "incremental_directions_blanked": int(inc_blank[i]),
        })
    return {
        "n_points": n_points,
        "n_frames": int(len(frames)),
        "ever_lost": int(lost.any(axis=0).sum()),
        "frame_dt_min": frame_dt,
        "grid_interval_um": spacing_um,
        "g_eig_min": eig_min,
        "stretch_ratio_tol": ratio_tol,
        "units": {
            "length": "um",
            "time": "min",
            "stretch": "1",
            "strain": "1",
            "strain_rate": "1/min",
            "area_ratio": "1",
            "area_rate": "1/min",
        },
        "frames": frames,
    }


def print_report(report: dict) -> None:
    print(f"{report['n_points']} lattice points, "
          f"frame dt {report['frame_dt_min']} min, "
          f"grid interval {report['grid_interval_um']} um")
    print(f"ever lost: {report['ever_lost']} of {report['n_points']}")
    for frame in report["frames"]:
        print(
            f"t={frame['t']}: "
            f"lost {frame['lost']} ({frame['lost_fraction']:.1%}), "
            f"unsupported {frame['unsupported']} ({frame['unsupported_fraction']:.1%}), "
            f"not_pd {frame['not_pd']} ({frame['not_pd_fraction']:.1%}), "
            f"directions blanked cumulative {frame['cumulative_directions_blanked']}, "
            f"incremental {frame['incremental_directions_blanked']}"
        )


def save_deformation(path: str,
                     t_index: np.ndarray,
                     fields: dict,
                     report: dict) -> None:
    payload = {
        "t_index": np.asarray(t_index),
        "g": fields["g"],
        "lost": fields["lost"],
        "unsupported": fields["unsupported"],
        "not_pd": fields["not_pd"],
        "report_json": np.array(json.dumps(report, indent=2)),
    }
    for name, values in fields["cumulative"].items():
        payload[f"cum_{name}"] = values
    for name, values in fields["incremental"].items():
        payload[f"inc_{name}"] = values
    np.savez_compressed(path, **payload)


def output_path(trace_path: str, out_dir: str | None) -> str:
    directory = out_dir if out_dir is not None else os.path.dirname(trace_path)
    stem = os.path.basename(trace_path).removesuffix(".npz")
    return os.path.join(directory, f"{stem}-deformation.npz")


def main() -> None:
    with np.load(TRACE_PATH) as data:
        metadata = json.loads(str(data["meta_json"]))
        x_px = np.array(data["x_px"])
        y_px = np.array(data["y_px"])
        z_slice = np.array(data["z_slice"])
        t_index = np.array(data["t_index"])
    frame_dt = resolve_frame_dt(metadata)
    dx, dy = material_spacing(x_px, y_px, metadata)
    x_um, y_um, z_um = positions_um(x_px, y_px, z_slice, metadata)
    fields = deformation_fields(x_um, y_um, z_um, dx, dy, t_index, frame_dt)
    print_report(fields["report"])
    path = output_path(TRACE_PATH, OUT_DIR)
    save_deformation(path, t_index, fields, fields["report"])
    print(f"Saved {path}")


def _assert_close(actual: np.ndarray, expected: float | np.ndarray, label: str) -> None:
    if not np.allclose(actual, expected, atol=1e-8, equal_nan=True):
        raise AssertionError(f"{label}: max abs {np.nanmax(np.abs(actual - expected))}")


def synthetic_check() -> None:
    """Known stretches, a z-unit conversion, a lost-point halo, and a collapse."""
    from piv_forward_trace import blank_incomplete

    ny, nx = 6, 7
    interval = 10.0
    xy_um = 0.5
    z_um = 2.5
    frame_dt = 2.0
    slope = 0.75
    columns, rows = np.meshgrid(np.arange(nx), np.arange(ny))
    x0 = columns * interval
    y0 = rows * interval
    hole = (3, 4)

    x_px = np.zeros((5, ny, nx))
    y_px = np.zeros_like(x_px)
    z_slice = np.zeros_like(x_px)
    x_px[0], y_px[0] = x0, y0
    x_px[1], y_px[1] = 2 * x0, y0
    x_px[2], y_px[2] = x0, y0
    x_px[2][hole] = y_px[2][hole] = z_slice[2][hole] = np.nan
    x_px[3], y_px[3] = x0, y0
    z_slice[3] = (slope * x0 * xy_um) / z_um
    x_px[4] = 0
    y_px[4] = y0

    metadata = {
        "grid_interval_px": interval,
        "xy_um_per_px": xy_um,
        "z_um_per_slice": z_um,
        "frame_dt_min": frame_dt,
    }
    t_index = np.array([0, 1, 2, 4, 5])
    dx, dy = material_spacing(x_px, y_px, metadata)
    _assert_close(np.array(dx), interval * xy_um, "dx")
    _assert_close(np.array(step_minutes(t_index, frame_dt)), np.array([2, 2, 4, 2]), "dt")
    x, y, z = positions_um(x_px, y_px, z_slice, metadata)
    fields = deformation_fields(x, y, z, dx, dy, t_index, frame_dt)
    usable = ~fields["lost"] & ~fields["unsupported"] & ~fields["not_pd"]
    if np.any(fields["lost"] & fields["unsupported"]) or np.any(fields["lost"] & fields["not_pd"]):
        raise AssertionError("defect masks overlap")
    if np.any(fields["unsupported"] & fields["not_pd"]):
        raise AssertionError("unsupported and not_pd overlap")
    _assert_close(fields["g"][0], np.eye(2), "flat metric")

    cumulative = fields["cumulative"]
    incremental = fields["incremental"]
    _assert_close(cumulative["lambda_min"][0], 1, "identity lambda_min")
    _assert_close(cumulative["lambda_max"][0], 1, "identity lambda_max")
    _assert_close(cumulative["strain_min"][0], 0, "identity strain")
    _assert_close(cumulative["area_ratio"][0], 1, "identity area")
    if np.isfinite(cumulative["p_min"][0]).any() or np.isfinite(incremental["lambda_min"][0]).any():
        raise AssertionError("frame 0 directions or incremental values should be empty")

    _assert_close(cumulative["lambda_max"][1], 2, "stretch lambda_max")
    _assert_close(cumulative["lambda_min"][1], 1, "stretch lambda_min")
    _assert_close(cumulative["strain_max"][1], 1, "stretch strain")
    _assert_close(cumulative["E_max"][1], 1.5, "stretch Green-Lagrange")
    _assert_close(cumulative["E_min"][1], 0, "stretch Green-Lagrange min")
    _assert_close(cumulative["area_ratio"][1], 2, "stretch area")
    _assert_close(cumulative["p_max"][1], np.array([1.0, 0.0, 0.0]), "stretch p_max")
    _assert_close(cumulative["p_min"][1], np.array([0.0, 1.0, 0.0]), "stretch p_min")
    _assert_close(incremental["lambda_max"][1], 2, "rate lambda")
    _assert_close(incremental["strain_rate_max"][1], 0.5, "strain rate")
    _assert_close(incremental["strain_rate_min"][1], 0, "strain rate min")
    _assert_close(incremental["GL_rate_max"][1], 0.75, "GL rate")
    _assert_close(incremental["log_rate_max"][1], np.log(2) / 2, "log rate")
    _assert_close(incremental["log_rate_min"][1], 0, "log rate min")
    _assert_close(incremental["area_rate"][1], np.log(2) / 2, "area rate")

    if not fields["lost"][2][hole] or fields["unsupported"][2][hole]:
        raise AssertionError("the dropped point should be lost only")
    for neighbour in ((3, 3), (3, 5), (2, 4), (4, 4)):
        if not fields["unsupported"][2][neighbour] or fields["lost"][2][neighbour]:
            raise AssertionError(f"neighbour {neighbour} should be unsupported")
        if np.isfinite(cumulative["lambda_min"][2][neighbour]):
            raise AssertionError(f"neighbour {neighbour} should have no stretch")
    for diagonal in ((2, 3), (2, 5), (4, 3), (4, 5)):
        if fields["lost"][2][diagonal] or fields["unsupported"][2][diagonal]:
            raise AssertionError(f"diagonal {diagonal} should stay usable")
        _assert_close(cumulative["lambda_min"][2][diagonal], 1, f"diagonal {diagonal}")
    _assert_close(incremental["lambda_min"][2, 0, 0], 0.5, "return stretch")
    _assert_close(incremental["strain_rate_min"][2, 0, 0], -0.25, "return rate")

    tilt = np.sqrt(1 + slope**2)
    _assert_close(fields["g"][3, 2, 2], np.diag([1 + slope**2, 1]), "tilt metric")
    _assert_close(cumulative["lambda_max"][3], tilt, "tilt stretch")
    _assert_close(cumulative["lambda_min"][3], 1, "tilt lambda_min")
    _assert_close(cumulative["area_ratio"][3], tilt, "tilt area")
    _assert_close(cumulative["p_max"][3], np.array([1.0, 0.0, 0.0]), "tilt direction")
    _assert_close(incremental["lambda_max"][3, 0, 0], tilt, "tilt step stretch")
    _assert_close(incremental["strain_rate_max"][3, 0, 0], (tilt - 1) / 4, "tilt rate")
    _assert_close(incremental["area_rate"][3, 0, 0], np.log(tilt) / 4, "tilt area rate")
    if np.isfinite(incremental["lambda_max"][3][hole]):
        raise AssertionError("a step out of a lost point should stay empty")

    if not fields["not_pd"][4].all() or fields["lost"][4].any() or fields["unsupported"][4].any():
        raise AssertionError("collapsed frame should be entirely not positive definite")
    if np.isfinite(cumulative["lambda_min"][4]).any() or np.isfinite(incremental["lambda_min"][4]).any():
        raise AssertionError("collapsed frame should not produce stretches")

    pair = usable[1:] & usable[:-1]
    if not np.array_equal(np.isfinite(cumulative["lambda_min"]), usable & usable[0]):
        raise AssertionError("cumulative stretches do not follow the usable mask")
    if not np.array_equal(np.isfinite(incremental["lambda_min"][1:]), pair):
        raise AssertionError("incremental stretches do not follow the usable pair")

    report = fields["report"]
    if report["frames"][0]["cumulative_directions_blanked"] != ny * nx:
        raise AssertionError("frame 0 directions should all be blanked")
    if report["frames"][0]["incremental_directions_blanked"] != 0:
        raise AssertionError("frame 0 has no incremental directions to blank")
    if report["frames"][2]["lost"] != 1 or report["frames"][2]["unsupported"] != 4:
        raise AssertionError(f"halo counts: {report['frames'][2]}")
    if report["frames"][4]["not_pd"] != ny * nx:
        raise AssertionError("collapsed frame count")

    # A tilted reference puts the principal direction out of the xy plane, and
    # the z component is wrong if slices are not converted with z_um_per_slice.
    z_ref = (slope * x0 * xy_um) / z_um
    tilted_x, tilted_y, tilted_z = positions_um(
        np.stack([x0, 2 * x0]),
        np.stack([y0, y0]),
        np.stack([z_ref, z_ref]),
        metadata,
    )
    tilted = deformation_fields(
        tilted_x, tilted_y, tilted_z, dx, dy, np.array([0, 1]), frame_dt,
    )
    stretch = np.sqrt((4 + slope**2) / (1 + slope**2))
    direction = np.array([1.0, 0.0, slope]) / np.sqrt(1 + slope**2)
    _assert_close(tilted["g"][0, 2, 2], np.diag([1 + slope**2, 1]), "sloped metric")
    _assert_close(tilted["cumulative"]["lambda_max"][1], stretch, "sloped stretch")
    _assert_close(tilted["cumulative"]["lambda_min"][1], 1, "sloped lambda_min")
    _assert_close(tilted["cumulative"]["E_max"][1], 0.5 * (stretch**2 - 1), "sloped E")
    _assert_close(tilted["cumulative"]["area_ratio"][1], stretch, "sloped area")
    _assert_close(tilted["cumulative"]["p_max"][1], direction, "sloped p_max")
    _assert_close(tilted["cumulative"]["p_min"][1], np.array([0.0, 1.0, 0.0]), "sloped p_min")
    norms = np.linalg.norm(tilted["cumulative"]["p_max"][1], axis=-1)
    _assert_close(norms, 1, "direction norm")

    uneven = np.array(x_px, copy=True)
    uneven[0, 0, 1] = uneven[0, 0, 0] + 3
    try:
        material_spacing(uneven, y_px, metadata)
    except ValueError:
        pass
    else:
        raise AssertionError("uneven initial spacing should be rejected")
    try:
        step_minutes(np.array([0, 0]), frame_dt)
    except ValueError:
        pass
    else:
        raise AssertionError("a repeated time index should be rejected")

    global FRAME_DT_MIN
    saved = FRAME_DT_MIN
    try:
        FRAME_DT_MIN = 5.0
        if resolve_frame_dt({"frame_dt_min": 3.0}) != 5.0:
            raise AssertionError("config frame dt should override the trace")
        FRAME_DT_MIN = None
        if resolve_frame_dt(metadata) != frame_dt:
            raise AssertionError("trace frame dt should be used when the config is empty")
        try:
            resolve_frame_dt({})
        except ValueError:
            pass
        else:
            raise AssertionError("missing frame dt should be rejected")
        try:
            resolve_frame_dt({"frame_dt_min": 0})
        except ValueError:
            pass
        else:
            raise AssertionError("a zero frame dt should be rejected")
    finally:
        FRAME_DT_MIN = saved

    xs = np.array([1.0, 2.0, 3.0])
    ys = np.array([1.0, np.nan, 3.0])
    zs = np.array([1.0, 2.0, np.nan])
    missing = blank_incomplete(xs, ys, zs)
    if missing.tolist() != [False, True, True] or np.isfinite(xs[1:]).any() or np.isfinite(ys[1:]).any():
        raise AssertionError("incomplete points should be blanked in every coordinate")
    if not np.isfinite([xs[0], ys[0], zs[0]]).all():
        raise AssertionError("a complete point should be left alone")

    print("synthetic check passed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        synthetic_check()
    else:
        main()
