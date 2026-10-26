"""
Notochord length and init/end ellipse shape from ImageJ ROI zips.

Reads every roi zip in ROI_DIR, expecting ROIs named [date]-[sample]-[roiname]
with roiname in {nc, init, end}. The nc ROI is a straight line whose length is
measured; init and end are polygons that get a best-fit ellipse. One output row
per [date]-[sample], appended to any rows already in the output csv.

Ellipse fitting follows ImageJ's "Fit ellipse": the ellipse shares the
polygon's centroid, orientation and second moments, then is rescaled so its
area equals the polygon area. Moments are computed analytically from the
polygon vertices rather than from a pixel mask, so values differ from ImageJ
by well under a percent. Aspect ratio is unaffected by the area rescaling.

All lengths are in pixels unless PIXEL_SIZE is set.
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import roifile

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
ROI_DIR = r"D:\Ruoheng_Li\20261001-cut_all"
OUTPUT_CSV = os.path.join(ROI_DIR, "cut_roi_measurements.csv")

# Length per pixel; leave at 1.0 to report pixels.
PIXEL_SIZE = 1.0

ROI_KINDS = ("nc", "init", "end")
# ─────────────────────────────────────────────


def sample_sort_key(sample: str) -> tuple[str, int, str]:
    """Sort by letter prefix then number, so e4 comes before e10."""
    match = re.match(r"^([a-z]+)(\d+)(.*)$", sample)
    if not match:
        return (sample, 0, "")
    prefix, number, rest = match.groups()
    return (prefix, int(number), rest)


def read_rois(roi_dir: str) -> dict[tuple[str, str], dict[str, roifile.ImagejRoi]]:
    """Map (date, sample) to its {roiname: roi} across all zips in roi_dir."""
    zip_paths = sorted(glob.glob(os.path.join(roi_dir, "*.zip")))
    if not zip_paths:
        raise FileNotFoundError(f"No roi zips found in {roi_dir}")

    samples: dict[tuple[str, str], dict[str, roifile.ImagejRoi]] = {}
    for zip_path in zip_paths:
        for roi in roifile.roiread(zip_path):
            fields = roi.name.split("-")
            if len(fields) != 3:
                raise ValueError(
                    f"ROI {roi.name!r} in {os.path.basename(zip_path)} is not "
                    "named [date]-[sample]-[roiname]"
                )
            date, sample, kind = fields
            if kind not in ROI_KINDS:
                raise ValueError(
                    f"ROI {roi.name!r} has unexpected roiname {kind!r}, "
                    f"expected one of {ROI_KINDS}"
                )
            key = (date, sample)
            if kind in samples.setdefault(key, {}):
                raise ValueError(f"Duplicate ROI {roi.name!r}")
            samples[key][kind] = roi
    return samples


def line_length(roi: roifile.ImagejRoi) -> float:
    """Total length of a line or polyline ROI."""
    points = np.asarray(roi.coordinates(), dtype=float)
    if len(points) < 2:
        raise ValueError(f"ROI {roi.name!r} has fewer than two points")
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def polygon_moments(points: np.ndarray) -> tuple[float, float, float, float]:
    """Area and central second moments (mu_xx, mu_yy, mu_xy) of a polygon."""
    x, y = points[:, 0], points[:, 1]
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_next - x_next * y

    area = cross.sum() / 2.0
    centroid_x = ((x + x_next) * cross).sum() / (6.0 * area)
    centroid_y = ((y + y_next) * cross).sum() / (6.0 * area)

    moment_xx = (cross * (x**2 + x * x_next + x_next**2)).sum() / 12.0
    moment_yy = (cross * (y**2 + y * y_next + y_next**2)).sum() / 12.0
    moment_xy = (
        cross
        * (2 * x * y + x * y_next + x_next * y + 2 * x_next * y_next)
    ).sum() / 24.0

    return (
        abs(area),
        moment_xx / area - centroid_x**2,
        moment_yy / area - centroid_y**2,
        moment_xy / area - centroid_x * centroid_y,
    )


def fit_ellipse(roi: roifile.ImagejRoi) -> tuple[float, float]:
    """Major and minor axis of the ellipse best fitting a polygon ROI."""
    points = np.asarray(roi.coordinates(), dtype=float)
    if len(points) < 3:
        raise ValueError(f"ROI {roi.name!r} has fewer than three points")

    area, mu_xx, mu_yy, mu_xy = polygon_moments(points)

    # Semi-axes of the ellipse with matching second moments.
    half_trace = (mu_xx + mu_yy) / 2.0
    offset = np.hypot((mu_xx - mu_yy) / 2.0, mu_xy)
    semi_major = 2.0 * np.sqrt(max(half_trace + offset, 0.0))
    semi_minor = 2.0 * np.sqrt(max(half_trace - offset, 0.0))

    # Rescale so the ellipse area equals the polygon area, as ImageJ does.
    scale = np.sqrt(area / (np.pi * semi_major * semi_minor))
    return float(2.0 * semi_major * scale), float(2.0 * semi_minor * scale)


def measure(samples: dict[tuple[str, str], dict[str, roifile.ImagejRoi]]) -> pd.DataFrame:
    rows = []
    for (date, sample), rois in samples.items():
        missing = [kind for kind in ROI_KINDS if kind not in rois]
        if missing:
            print(f"  {date}-{sample}: missing {', '.join(missing)} ROI")

        row = {"date": date, "sample": sample, "nc": np.nan}
        if "nc" in rois:
            row["nc"] = line_length(rois["nc"]) * PIXEL_SIZE

        for kind in ("init", "end"):
            major = minor = np.nan
            if kind in rois:
                major, minor = fit_ellipse(rois[kind])
                major *= PIXEL_SIZE
                minor *= PIXEL_SIZE
            row[f"{kind}_major"] = major
            row[f"{kind}_minor"] = minor
            row[f"{kind}_ar"] = major / minor if minor else np.nan

        rows.append(row)

    df = pd.DataFrame(rows)
    df["sort_key"] = df["sample"].apply(sample_sort_key)
    df = df.sort_values(["date", "sort_key"]).drop(columns="sort_key")
    return df.reset_index(drop=True)


def append_rows(df: pd.DataFrame, output_csv: str) -> None:
    """
    Add rows to output_csv without touching the rows already in it.

    Samples already recorded there are skipped, and the new rows are written in
    the existing column order so columns added to the csv by hand survive.
    """
    if not os.path.exists(output_csv):
        df.to_csv(output_csv, index=False, float_format="%.3f")
        print(f"Wrote {len(df)} rows to {output_csv}")
        return

    existing = pd.read_csv(output_csv, dtype={"date": str, "sample": str})
    recorded = set(zip(existing["date"], existing["sample"]))
    is_new = [
        (date, sample) not in recorded
        for date, sample in zip(df["date"], df["sample"])
    ]
    skipped = len(df) - sum(is_new)
    if skipped:
        print(f"  {skipped} sample(s) already in the csv, left as they are")

    new_rows = df[is_new]
    if new_rows.empty:
        print(f"Nothing to append to {output_csv}")
        return

    unknown = [col for col in new_rows.columns if col not in existing.columns]
    if unknown:
        raise KeyError(f"Columns missing from {output_csv}: {unknown}")

    new_rows = new_rows.reindex(columns=existing.columns)
    new_rows.to_csv(output_csv, mode="a", header=False, index=False, float_format="%.3f")
    print(f"Appended {len(new_rows)} rows to {output_csv} ({len(existing)} already there)")


def main() -> None:
    samples = read_rois(ROI_DIR)
    print(f"Read {len(samples)} samples from {ROI_DIR}")

    df = measure(samples)
    append_rows(df, OUTPUT_CSV)


if __name__ == "__main__":
    main()
