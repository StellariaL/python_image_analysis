"""
Mean ROI intensity per z slice for ROCKi bead patches.

Reads rectangular "[sample]-patch" ROIs from an ImageJ ROI zip and measures
the mean intensity inside each ROI on every z slice of the matching 4-channel
stack. Writes one csv per channel (z slices as rows, samples as columns) and
a figure with one subplot per channel, one colour per sample.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import roifile
import tifffile

# ─────────────────────────────────────────────
# CONFIG  ← edit these
# ─────────────────────────────────────────────
TIFF_DIR = r"D:\Ruoheng_Li\20260925\20x\ROCKibead6h"
ROI_ZIP = r"D:\Ruoheng_Li\20260925\20x\ROCKibead-patch_roi.zip"
OUTPUT_DIR = TIFF_DIR
OUTPUT_PREFIX = "ROCKibead6h-patch"

# Channels to measure, as 1-based numbers matching the acquisition order
# (1 hoechst, 2 pha, 3 pMLC, 4 Bra).
CHANNELS = {2: "pha", 3: "pMLC"}

ROI_SUFFIX = "-patch"
COLORMAP = "tab10"
# ─────────────────────────────────────────────


def sample_sort_key(sample: str) -> tuple[str, int, str]:
    """Sort by letter prefix then number, so e4 comes before e10."""
    match = re.match(r"^([a-z]+)(\d+)(.*)$", sample)
    if not match:
        return (sample, 0, "")
    prefix, number, rest = match.groups()
    return (prefix, int(number), rest)


def read_rois(roi_zip: str) -> dict[str, tuple[int, int, int, int]]:
    """Map sample name to (left, top, right, bottom) pixel bounds."""
    rois = {}
    for roi in roifile.roiread(roi_zip):
        name = roi.name
        if not name.endswith(ROI_SUFFIX):
            raise ValueError(f"ROI {name!r} does not end with {ROI_SUFFIX!r}")
        sample = name[: -len(ROI_SUFFIX)]
        rois[sample] = (roi.left, roi.top, roi.right, roi.bottom)
    return rois


def find_stacks(tiff_dir: str, samples: list[str]) -> dict[str, str]:
    """Map sample name to its tif, matching the -<sample>- field in the name."""
    paths = {}
    for filename in os.listdir(tiff_dir):
        if not filename.lower().endswith(".tif"):
            continue
        for sample in samples:
            if f"-{sample}-" in filename:
                if sample in paths:
                    raise ValueError(
                        f"Multiple tifs match sample {sample!r}: "
                        f"{os.path.basename(paths[sample])}, {filename}"
                    )
                paths[sample] = os.path.join(tiff_dir, filename)
    return paths


def measure_stack(
    path: str, bounds: tuple[int, int, int, int]
) -> dict[int, np.ndarray]:
    """Mean intensity inside the ROI on each z slice, per requested channel."""
    left, top, right, bottom = bounds
    stack = tifffile.memmap(path)
    try:
        n_z, n_c, height, width = stack.shape
        # Clip so an ROI drawn slightly outside the canvas still measures.
        y0, y1 = max(0, top), min(height, bottom)
        x0, x1 = max(0, left), min(width, right)
        if y0 >= y1 or x0 >= x1:
            raise ValueError(f"ROI {bounds} lies outside image {width}x{height}")

        profiles = {}
        for channel in CHANNELS:
            index = channel - 1
            if index >= n_c:
                raise ValueError(f"{path} has {n_c} channels, need channel {channel}")
            patch = stack[:, index, y0:y1, x0:x1]
            profiles[channel] = patch.mean(axis=(1, 2), dtype=np.float64)
        return profiles
    finally:
        # Release the file handle before the next (multi-GB) stack is opened.
        del stack


def plot_profiles(
    tables: dict[int, pd.DataFrame], colors: dict[str, tuple]
) -> plt.Figure:
    fig, axes = plt.subplots(
        len(tables), 1, figsize=(9, 4 * len(tables)), sharex=True
    )
    axes = np.atleast_1d(axes)

    for ax, (channel, table) in zip(axes, tables.items()):
        for sample in table.columns:
            series = table[sample].dropna()
            ax.plot(series.index, series.to_numpy(), color=colors[sample],
                    label=sample, linewidth=1.5)
        ax.set_ylabel("mean intensity")
        ax.set_title(f"channel {channel} ({CHANNELS[channel]})")
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("z slice")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="sample",
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
    fig.tight_layout()
    return fig


def main() -> None:
    rois = read_rois(ROI_ZIP)
    samples = sorted(rois, key=sample_sort_key)
    stacks = find_stacks(TIFF_DIR, samples)

    missing = [s for s in samples if s not in stacks]
    if missing:
        raise FileNotFoundError(f"No tif found for samples: {', '.join(missing)}")

    profiles = {channel: {} for channel in CHANNELS}
    for sample in samples:
        path = stacks[sample]
        print(f"Measuring {sample} ({os.path.basename(path)})")
        for channel, values in measure_stack(path, rois[sample]).items():
            # 1-based z so slice numbers match ImageJ.
            profiles[channel][sample] = pd.Series(
                values, index=np.arange(1, len(values) + 1)
            )

    tables = {}
    for channel, columns in profiles.items():
        table = pd.DataFrame(columns).reindex(columns=samples)
        table.index.name = "z"
        tables[channel] = table

        out_path = os.path.join(
            OUTPUT_DIR, f"{OUTPUT_PREFIX}_z_profile_C{channel}-{CHANNELS[channel]}.csv"
        )
        table.to_csv(out_path)
        print(f"Saved {out_path}")

    palette = plt.get_cmap(COLORMAP)
    colors = {sample: palette(i % palette.N) for i, sample in enumerate(samples)}

    fig = plot_profiles(tables, colors)
    fig_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_PREFIX}_z_profile.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"Saved {fig_path}")

    plt.show()


if __name__ == "__main__":
    main()
