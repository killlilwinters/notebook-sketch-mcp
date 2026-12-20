"""Automatic camera optics, sensor noise, paper fiber, and lighting estimation."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import curve_fit


@dataclass
class PaperOptics:
    """Estimated photographic and optical properties of a notebook page photo."""

    mean_paper_rgb: tuple[float, float, float]
    mean_luminance: float
    is_dim_photo: bool
    psf_sigma: float
    luma_noise_std: float
    chroma_noise_std: tuple[float, float, float]
    noise_corr_sigma: float
    lighting_vector: tuple[float, float]
    lighting_strength: float
    fiber_contrast: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mean_paper_rgb"] = [round(v, 2) for v in self.mean_paper_rgb]
        d["chroma_noise_std"] = [round(v, 3) for v in self.chroma_noise_std]
        d["lighting_vector"] = [round(v, 4) for v in self.lighting_vector]
        for k in (
            "mean_luminance",
            "psf_sigma",
            "luma_noise_std",
            "noise_corr_sigma",
            "lighting_strength",
            "fiber_contrast",
        ):
            d[k] = round(float(d[k]), 3)
        return d


def estimate_lighting_vector(lum: np.ndarray) -> tuple[tuple[float, float], float]:
    """Fit a smooth illumination plane across the page to find the light source direction."""
    h, w = lum.shape
    small_w = 160
    small_h = max(32, round(h * small_w / w))
    small = cv2.resize(lum, (small_w, small_h), interpolation=cv2.INTER_AREA)
    # Trim 10% border to avoid desk/binding shadows skewing the gradient
    mh = max(2, small_h // 10)
    mw = max(2, small_w // 10)
    patch = small[mh : small_h - mh, mw : small_w - mw]
    ph, pw = patch.shape
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float64)
    xx = (xx / max(pw - 1, 1)) - 0.5
    yy = (yy / max(ph - 1, 1)) - 0.5
    A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    coef, _, _, _ = np.linalg.lstsq(A, patch.ravel().astype(np.float64), rcond=None)
    gx, gy = float(coef[0]), float(coef[1])
    mag = float(np.hypot(gx, gy))
    mean_l = max(float(patch.mean()), 1.0)
    strength = mag / mean_l
    if strength < 0.012:
        # Nearly uniform lighting -> gentle upper-left ambient light default
        return (-0.72, -0.69), strength
    return (gx / mag, gy / mag), strength


def estimate_noise_floor(im_f: np.ndarray) -> tuple[float, tuple[float, float, float], float, float]:
    """Estimate high-frequency luminance/chroma sensor noise and spatial denoising smoothness."""
    h, w = im_f.shape[:2]
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 4, 3 * w // 4
    patch = im_f[y0:y1, x0:x1]

    lp1 = cv2.GaussianBlur(patch, (0, 0), 1.4)
    lp3 = cv2.GaussianBlur(patch, (0, 0), 3.0)
    hp1 = patch - lp1
    hp3 = patch - lp3

    luma_hp1 = hp1.mean(axis=2)
    luma_hp3 = hp3.mean(axis=2)
    std1 = float(np.median(np.abs(luma_hp1)) * 1.4826)
    std3 = float(np.median(np.abs(luma_hp3)) * 1.4826)

    chroma_hp = hp3 - luma_hp3[:, :, None]
    chroma_std = tuple(float(np.median(np.abs(chroma_hp[:, :, c])) * 1.4826) for c in range(3))

    # Ratio std1 / std3 reveals whether camera ISP applied low-light spatial denoising
    ratio = std1 / max(std3, 1e-3)
    # Sharp un-denoised sensor ~ 0.78..0.90; soft denoised low-light sensor ~ 0.45..0.68
    noise_corr_sigma = float(np.clip((0.82 - ratio) * 3.0, 0.0, 1.25))

    # Paper fiber contrast relative to page brightness
    mean_l = max(float(patch.mean()), 1.0)
    fiber_contrast = std3 / mean_l
    return std3, chroma_std, noise_corr_sigma, fiber_contrast


def estimate_psf_sigma(
    im_f: np.ndarray,
    cell_px: float,
    warp_fn: Callable[[np.ndarray], np.ndarray] | None,
    usable_bounds: tuple[float, float, float, float] | None,
    is_dim: bool,
    noise_corr_sigma: float,
) -> float:
    """Estimate camera optical PSF Gaussian sigma from printed grid lines or paper grain."""
    px_scale = max(0.35, cell_px / 90.0)
    fallback = (1.55 if is_dim else 0.96) * px_scale

    if warp_fn is None or usable_bounds is None:
        return float(np.clip(fallback * (1.0 + 0.25 * noise_corr_sigma), 0.65, 3.2))

    gx0, gx1, gy0, gy1 = usable_bounds
    h, w = im_f.shape[:2]
    lum = im_f.mean(axis=2)

    # Sample perpendicular profiles across multiple interior vertical grid lines
    ix_start = int(np.ceil(gx0)) + 2
    ix_end = int(np.floor(gx1)) - 2
    if ix_end <= ix_start:
        return float(fallback)

    ts = np.linspace(-0.22, 0.22, 65)
    ys = np.linspace(max(gy0 + 1.0, gy0 + 0.2 * (gy1 - gy0)), min(gy1 - 1.0, gy1 - 0.2 * (gy1 - gy0)), 18)
    sigmas: list[float] = []
    step = max(1, (ix_end - ix_start) // 8)
    for gx in range(ix_start, ix_end + 1, step):
        profs = []
        for y in ys:
            pts = np.column_stack([gx + ts, np.full_like(ts, y)])
            px = warp_fn(pts)
            if (
                px[:, 0].min() < 2
                or px[:, 0].max() > w - 3
                or px[:, 1].min() < 2
                or px[:, 1].max() > h - 3
            ):
                continue
            vals = cv2.remap(
                lum,
                px[:, 0:1].astype(np.float32),
                px[:, 1:2].astype(np.float32),
                cv2.INTER_LINEAR,
            )[:, 0]
            profs.append(-vals)
        if len(profs) < 4:
            continue
        prof = np.mean(profs, axis=0)
        xs_px = ts * cell_px
        pk = int(np.argmax(prof))
        amp = float(prof[pk] - np.percentile(prof, 15))
        if amp < 2.0:
            continue
        try:
            popt, _ = curve_fit(
                lambda x, a, b, mu, sig: a + b * np.exp(-0.5 * ((x - mu) / sig) ** 2),
                xs_px,
                prof,
                p0=[float(np.percentile(prof, 15)), amp, float(xs_px[pk]), 2.0 * px_scale],
                bounds=(
                    [-300.0, 0.5, -0.12 * cell_px, 0.5],
                    [300.0, 120.0, 0.12 * cell_px, 8.0 * px_scale],
                ),
                maxfev=800,
            )
            line_sig = abs(float(popt[3]))
            # Deconvolve nominal printed grid-line half-width (~0.015 * cell_px)
            intrinsic = 0.015 * cell_px
            if line_sig > intrinsic * 1.1:
                opt_sig = float(np.sqrt(max(0.25, line_sig**2 - intrinsic**2)))
                if 0.45 * px_scale <= opt_sig <= 3.2 * px_scale:
                    sigmas.append(opt_sig)
        except Exception:
            continue

    if not sigmas:
        return float(np.clip(fallback * (1.0 + 0.25 * noise_corr_sigma), 0.65, 3.2))

    measured = float(np.median(sigmas))
    # Blend gently with resolution-normalized prior for stability across dim/noisy sheets
    prior = (1.50 if is_dim else 0.94) * px_scale * (1.0 + 0.18 * noise_corr_sigma)
    est = 0.55 * measured + 0.45 * prior
    return float(np.clip(est, 0.65 * px_scale, 2.25 * px_scale))


def estimate_optics(
    image_rgb: np.ndarray,
    cell_px: float,
    warp_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    usable_bounds: tuple[float, float, float, float] | None = None,
) -> PaperOptics:
    """Automatically estimate camera optics, noise floor, and lighting on a notebook image."""
    im_f = image_rgb.astype(np.float32)
    h, w = im_f.shape[:2]
    center = im_f[h // 5 : 4 * h // 5, w // 5 : 4 * w // 5]
    mean_rgb = tuple(float(v) for v in center.mean(axis=(0, 1)))
    mean_lum = float(np.mean(mean_rgb))
    is_dim = mean_lum < 138.0

    lum = im_f.mean(axis=2)
    light_vec, light_str = estimate_lighting_vector(lum)
    luma_std, chroma_std, corr_sig, fiber_c = estimate_noise_floor(im_f)
    psf_sig = estimate_psf_sigma(im_f, cell_px, warp_fn, usable_bounds, is_dim, corr_sig)

    return PaperOptics(
        mean_paper_rgb=mean_rgb,
        mean_luminance=mean_lum,
        is_dim_photo=is_dim,
        psf_sigma=psf_sig,
        luma_noise_std=luma_std,
        chroma_noise_std=chroma_std,
        noise_corr_sigma=corr_sig,
        lighting_vector=light_vec,
        lighting_strength=light_str,
        fiber_contrast=fiber_c,
    )
