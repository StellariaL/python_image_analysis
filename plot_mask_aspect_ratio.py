"""
Plot aspect ratio and area over time for each labelled object in a tracking mask TIFF.

Each unique intensity (except 0) is one object. Aspect ratio is
major_axis_length / minor_axis_length from regionprops. Area is the number
of pixels carrying the object's label in a frame.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.measure import regionprops
from tifffile import imread

TIF_PATH = Path(
    r"D:\Ruoheng_Li\20261116-sparsemem_live\1116-memlive-e1-v-10x-memGFP-tracking.tif"
)
OUT_DIR = TIF_PATH.parent
CSV_PATH = OUT_DIR / f"{TIF_PATH.stem}_measurements.csv"
COLOUR_PATH = OUT_DIR / f"{TIF_PATH.stem}_colourcode.csv"
FIG_PATH = OUT_DIR / f"{TIF_PATH.stem}_aspect_ratio.png"
AREA_FIG_PATH = OUT_DIR / f"{TIF_PATH.stem}_area.png"


def measure_object(frame: np.ndarray, label: int) -> tuple[int, float | None]:
    binary = frame == label
    area = np.count_nonzero(binary)
    if area == 0:
        return 0, None
    props = regionprops(binary.astype(np.uint8))[0]
    minor = props.minor_axis_length
    aspect_ratio = props.major_axis_length / minor if minor > 0 else None
    return area, aspect_ratio


def main() -> None:
    stack = imread(str(TIF_PATH))
    if stack.ndim != 3:
        raise ValueError(f"Expected TYX stack, got shape {stack.shape}")

    labels = sorted(int(v) for v in np.unique(stack) if v != 0)
    colour_table = pd.read_csv(COLOUR_PATH, dtype={"label": int, "colour": str})
    colours = {
        label: "#" + colour.strip().lstrip("#")
        for label, colour in colour_table[["label", "colour"]].itertuples(index=False, name=None)
    }
    missing_colours = [label for label in labels if label not in colours]
    if missing_colours:
        raise ValueError(f"Missing colours for labels {missing_colours} in {COLOUR_PATH}")

    n_frames = stack.shape[0]
    rows = []

    for t in range(n_frames):
        frame = stack[t]
        for label in labels:
            area, ar = measure_object(frame, label)
            if area > 0:
                rows.append({"frame": t, "label": label, "area_px2": area, "aspect_ratio": ar})

    df = pd.DataFrame(rows, columns=["frame", "label", "area_px2", "aspect_ratio"])
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {CSV_PATH} ({len(df)} rows, labels={labels})")

    plot_measurement(
        df, labels, colours, "aspect_ratio", "Aspect ratio (major / minor)", FIG_PATH
    )
    plot_measurement(
        df, labels, colours, "area_px2", "Area (px²)", AREA_FIG_PATH, frames=range(n_frames)
    )
    if plt.get_backend().lower() != "agg":
        plt.show()


def plot_measurement(
    df: pd.DataFrame,
    labels: list[int],
    colours: dict[int, str],
    column: str,
    ylabel: str,
    path: Path,
    frames: range | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for label in labels:
        sub = df[df["label"] == label].sort_values("frame")
        values = sub.set_index("frame")[column].dropna()
        if values.empty:
            continue
        if frames is not None:
            values = values.reindex(frames)
        ax.plot(
            values.index,
            values,
            marker="o",
            markersize=3,
            linewidth=1.5,
            color=colours[label],
            label=str(label),
        )

    ax.set_xlabel("Frame")
    ax.set_ylabel(ylabel)
    ax.set_title(TIF_PATH.stem)
    if ax.lines:
        ax.legend(title="Object", loc="best", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"Saved {path}")
    if plt.get_backend().lower() == "agg":
        plt.close(fig)


if __name__ == "__main__":
    main()
