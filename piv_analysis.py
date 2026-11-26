"""
OpenPIV pipeline approximating the PIVlab settings:
  FFT window deformation, 3 passes: 56/32 px, 32/16 px, 24/12 px (window/step)
  Gaussian subpixel estimator

NOTE: untested sketch. PIVSettings attribute names have changed between
openpiv-python versions, so check them against your installed version:
    python -c "from openpiv import windef; print(vars(windef.PIVSettings()))"
"""
from pathlib import Path

import numpy as np
from openpiv import windef

# ---- paths -----------------------------------------------------------------
IMG_DIR = Path("frames")        # one image per timepoint, e.g. t000.tif, t001.tif ...
OUT_DIR = Path("piv_out")
OUT_DIR.mkdir(exist_ok=True)

# ---- acquisition parameters (fill in) ---------------------------------------
PIXEL_SIZE_UM = 1.0             # um per pixel (from your confocal metadata)
DT_MIN = 5.0                    # minutes between frames

# ---- settings ----------------------------------------------------------------
s = windef.PIVSettings()
s.filepath_images = IMG_DIR
s.save_path = OUT_DIR
s.frame_pattern_a = "t*.tif"
s.frame_pattern_b = None        # consecutive-frame pairs (check how your version pairs files;
                                # some versions need explicit a/b patterns or sequence mode)

# PIVlab "step" is grid spacing, OpenPIV wants overlap = window - step
s.windowsizes = (56, 32, 24)
s.overlap = (24, 16, 12)        # 56-32, 32-16, 24-12
s.num_iterations = 3            # PIVlab repeats the last pass until quality slope < 0.025;
                                # here it is a fixed count, so test whether more passes change results

s.deformation_method = "symmetric"
s.subpixel_method = "gaussian"  # 3-point Gauss; close to, but not identical to, PIVlab's 2x3-point

# ---- validation / replacement (match what you used in PIVlab) ----------------
s.sig2noise_validate = True
s.sig2noise_threshold = 1.05
s.std_threshold = 4
s.median_threshold = 3
s.replace_vectors = True
s.smoothn = False

# ---- scaling -----------------------------------------------------------------
s.scaling_factor = 1.0 / PIXEL_SIZE_UM   # check: in many versions this is pixels per physical unit
s.dt = DT_MIN

s.save_plot = False
s.show_plot = False

if __name__ == "__main__":
    windef.piv(s)