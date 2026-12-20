"""Tests for automatic grid/perspective calibration, plain-paper fallback, and optics estimation."""

from pathlib import Path

import numpy as np
from PIL import Image

from notebook_sketch.calibration import PhotoTransform, calibrate_paper

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIGHT_PAPER = REPO_ROOT / "examples/papers/grid_bright.jpg"
DIM_PAPER = REPO_ROOT / "examples/papers/grid_dim.jpg"


def test_calibrate_bright_grid_paper():
    cal = calibrate_paper(BRIGHT_PAPER)
    assert cal.mode == "grid_detected"
    assert cal.fft_snr > 20.0
    assert cal.grid_cols >= 20
    assert cal.grid_rows >= 15
    assert 35.0 < cal.cell_px < 120.0
    assert not cal.optics.is_dim_photo
    assert 0.4 < cal.optics.psf_sigma < 3.0
    assert cal.optics.luma_noise_std > 1.0
    lx, ly = cal.optics.lighting_vector
    assert abs(np.hypot(lx, ly) - 1.0) < 1e-3


def test_calibrate_dim_grid_paper_with_transform():
    tf = PhotoTransform(
        crop=(0.06, 0.11, 0.88, 0.70),
        angle_deg=-2.5,
        perspective_tilt=(-0.028, 0.018),
        contrast=1.15,
        brightness=0.06,
    )
    cal = calibrate_paper(DIM_PAPER, transform=tf)
    assert cal.mode == "grid_detected"
    assert cal.fft_snr > 15.0
    assert cal.optics.is_dim_photo
    assert cal.optics.psf_sigma > 0.8
    gx0, gx1, gy0, gy1 = cal.usable_bounds
    assert (gx1 - gx0) > 20.0
    assert (gy1 - gy0) > 12.0


def test_plain_paper_fallback(tmp_path: Path):
    # Synthetic blank off-white paper with gentle noise and illumination gradient (no grid)
    rng = np.random.default_rng(7)
    h, w = 800, 1200
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 215.0 - 18.0 * (xx / w) - 10.0 * (yy / h)
    noise = rng.normal(0.0, 2.5, (h, w, 3)).astype(np.float32)
    img = np.clip(base[:, :, None] + noise, 0, 255).astype(np.uint8)
    p = tmp_path / "plain.png"
    Image.fromarray(img).save(p)

    cal = calibrate_paper(p)
    assert cal.mode == "plain_paper"
    assert cal.grid_cols == 34
    assert cal.cell_px > 20.0
    # Lighting gradient points toward brighter upper-left (-x, -y)
    assert cal.optics.lighting_vector[0] < -0.5
    assert cal.optics.lighting_vector[1] < -0.2
