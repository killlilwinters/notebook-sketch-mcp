"""Automatic notebook grid, perspective, curvature calibration and photographic variations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from notebook_sketch.optics import PaperOptics, estimate_optics

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


@dataclass
class PhotoTransform:
    """Optional photographic framing, angle, keystone, and tone variations."""

    crop: tuple[float, float, float, float] | None = None  # (x, y, w, h) normalized 0..1 or pixels
    angle_deg: float = 0.0
    perspective_tilt: tuple[float, float] = (0.0, 0.0)  # (kx, ky) mild keystone
    contrast: float = 1.0
    brightness: float = 0.0
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lighting_grad: tuple[float, float] = (0.0, 0.0)


@dataclass
class PaperCalibration:
    """Calibrated notebook page ready for dual-medium procedural rendering."""

    image: np.ndarray
    width: int
    height: int
    mode: str  # "grid_detected" | "plain_paper"
    grid_cols: int
    grid_rows: int
    cell_px_x: float
    cell_px_y: float
    cell_px: float
    detected_angle_deg: float
    fft_snr: float
    usable_bounds: tuple[float, float, float, float]  # (gx_min, gx_max, gy_min, gy_max)
    optics: PaperOptics
    _warp_impl: Callable[[np.ndarray], np.ndarray]

    def warp(self, pts: np.ndarray) -> np.ndarray:
        """Map grid coordinates (N, 2) -> final canvas pixel coordinates (N, 2)."""
        return self._warp_impl(np.asarray(pts, dtype=np.float64))

    def to_summary_dict(self) -> dict:
        gx0, gx1, gy0, gy1 = self.usable_bounds
        return {
            "width_px": self.width,
            "height_px": self.height,
            "calibration_mode": self.mode,
            "grid_cols": self.grid_cols,
            "grid_rows": self.grid_rows,
            "cell_px_x": round(self.cell_px_x, 2),
            "cell_px_y": round(self.cell_px_y, 2),
            "cell_px": round(self.cell_px, 2),
            "detected_angle_deg": round(self.detected_angle_deg, 3),
            "fft_snr": round(self.fft_snr, 2),
            "usable_grid_bounds": {
                "x_min": round(gx0, 2),
                "x_max": round(gx1, 2),
                "y_min": round(gy0, 2),
                "y_max": round(gy1, 2),
                "usable_cols": round(gx1 - gx0, 2),
                "usable_rows": round(gy1 - gy0, 2),
            },
            "optics": self.optics.to_dict(),
        }


def load_paper_image(image_path: str | Path) -> np.ndarray:
    """Load any supported photo (.heic, .jpg, .png, .webp) applying EXIF orientation."""
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Paper image not found: {p}")
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)
        return np.array(im.convert("RGB"), dtype=np.uint8)


def _build_cam_homography(
    w: int, h: int, angle_deg: float, kx: float, ky: float
) -> np.ndarray:
    cx, cy = w * 0.5, h * 0.5
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    T_neg = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_pos = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [kx / w, ky / h, 1.0]], dtype=np.float64)
    return T_pos @ K @ R @ T_neg


def _safe_inscribed_crop(
    M_cam: np.ndarray, w: int, h: int, margin_frac: float = 0.04
) -> tuple[int, int, int, int]:
    """Compute a clean crop rectangle guaranteed strictly inside the warped original paper."""
    inv_M = np.linalg.inv(M_cam)
    mx, my = w * margin_frac, h * margin_frac
    lo, hi = 0.0, 0.42
    best = (int(mx), int(my), int(w - mx), int(h - my))
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        x0 = w * mid
        y0 = h * mid
        x1 = w * (1.0 - mid)
        y1 = h * (1.0 - mid)
        corners = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.float64)
        orig = cv2.perspectiveTransform(corners, inv_M)[0]
        inside = (
            orig[:, 0].min() >= mx
            and orig[:, 0].max() <= w - mx
            and orig[:, 1].min() >= my
            and orig[:, 1].max() <= h - my
        )
        if inside:
            best = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
            hi = mid
        else:
            lo = mid
    return best


def _resolve_crop(
    transform: PhotoTransform, M_cam: np.ndarray, w: int, h: int
) -> tuple[int, int, int, int]:
    if transform.crop is not None:
        cx, cy, cw, ch = transform.crop
        if max(cx, cy, cw, ch) <= 1.001:
            x0 = int(round(cx * w))
            y0 = int(round(cy * h))
            x1 = int(round((cx + cw) * w))
            y1 = int(round((cy + ch) * h))
        else:
            x0, y0, x1, y1 = int(round(cx)), int(round(cy)), int(round(cx + cw)), int(round(cy + ch))
        x0 = max(0, min(w - 64, x0))
        y0 = max(0, min(h - 64, y0))
        x1 = max(x0 + 64, min(w, x1))
        y1 = max(y0 + 64, min(h, y1))
        return (x0, y0, x1, y1)

    if abs(transform.angle_deg) > 1e-3 or abs(transform.perspective_tilt[0]) > 1e-4 or abs(transform.perspective_tilt[1]) > 1e-4:
        return _safe_inscribed_crop(M_cam, w, h, margin_frac=0.05)

    # Default gentle paper margin trim if raw photo has narrow desk border
    return (0, 0, w, h)


def _apply_tone(img_u8: np.ndarray, tf: PhotoTransform) -> np.ndarray:
    if (
        abs(tf.contrast - 1.0) < 1e-4
        and abs(tf.brightness) < 1e-4
        and all(abs(g - 1.0) < 1e-4 for g in tf.white_balance)
        and all(abs(g) < 1e-4 for g in tf.lighting_grad)
    ):
        return img_u8
    h, w = img_u8.shape[:2]
    x = img_u8.astype(np.float32) / 255.0
    if abs(tf.contrast - 1.0) > 1e-4:
        mid = float(x.mean())
        x = mid + (x - mid) * tf.contrast
    if abs(tf.brightness) > 1e-4:
        x = x + tf.brightness
    gx, gy = tf.lighting_grad
    if abs(gx) > 1e-4 or abs(gy) > 1e-4:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = (xx / max(w - 1, 1)) - 0.5
        yy = (yy / max(h - 1, 1)) - 0.5
        x = x * (1.0 + gx * xx + gy * yy)[:, :, None]
    x = x * np.array(tf.white_balance, dtype=np.float32)[None, None, :]
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _grid_signal(img_rgb: np.ndarray) -> np.ndarray:
    """Extract enhanced positive grid-line response map from an RGB notebook photo."""
    im_f = img_rgb.astype(np.float32)
    lum = im_f.mean(axis=2)
    blur_r = max(5.0, min(img_rgb.shape[:2]) * 0.012)
    hp_lum = cv2.GaussianBlur(lum, (0, 0), blur_r) - lum

    # Blue/cyan printed notebook grids also pop in (B - R) relative to local background
    br = im_f[:, :, 2] - im_f[:, :, 0]
    hp_br = br - cv2.GaussianBlur(br, (0, 0), blur_r)

    sig = np.maximum(hp_lum, 0.0) + 0.65 * np.maximum(hp_br, 0.0)
    # Normalize robustly to unit scale
    scale = float(np.percentile(sig, 96))
    if scale < 1e-4:
        return np.zeros_like(sig)
    return np.clip(sig / scale, 0.0, 2.5)


def _detect_fft_grid(sig: np.ndarray) -> tuple[bool, float, float, float, float]:
    """Use 2D FFT on central paper region to find dominant grid orientation and pitches.

    Returns: (found, angle_deg, pitch_x, pitch_y, snr)
    """
    h, w = sig.shape
    # Work on a central square region so frequency axes are isotropic
    side = int(min(h, w) * 0.72)
    side = max(256, min(side, 1024))
    cy, cx = h // 2, w // 2
    half = int(min(h, w) * 0.36)
    crop = sig[cy - half : cy + half, cx - half : cx + half]
    scale = crop.shape[0] / float(side)
    patch = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA).astype(np.float64)
    patch -= patch.mean()

    win = np.hanning(side)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(patch * (win[:, None] * win[None, :]))))

    # Build frequency grid in cycles per `side`
    mid = side // 2
    yy, xx = np.mgrid[0:side, 0:side] - mid
    rr = np.hypot(xx, yy)
    ang = np.arctan2(yy, xx)  # -pi..pi

    # Realistic grid cell counts across the central square: 6 to 60 cells
    r_min = 6.0
    r_max = min(65.0, side * 0.28)
    annulus = (rr >= r_min) & (rr <= r_max)
    # Keep upper half-plane (and exclude tiny DC band) to avoid conjugate duplicates
    half_mask = annulus & ((yy > 0) | ((yy == 0) & (xx > 0)))

    bg = float(np.median(spec[half_mask]))
    if bg <= 1e-9:
        return False, 0.0, 0.0, 0.0, 0.0

    # Find primary frequency peak
    masked = np.where(half_mask, spec, 0.0)
    iy1, ix1 = np.unravel_index(int(np.argmax(masked)), spec.shape)
    p1 = float(spec[iy1, ix1])
    snr1 = p1 / bg
    fx1, fy1 = float(ix1 - mid), float(iy1 - mid)
    r1 = float(np.hypot(fx1, fy1))
    ang1 = float(np.arctan2(fy1, fx1))

    # Find orthogonal peak (~90 deg away, +/- 15 deg, similar pitch within 0.65x..1.55x)
    ang_diff = np.abs(np.arctan2(np.sin(ang - (ang1 + np.pi / 2)), np.cos(ang - (ang1 + np.pi / 2))))
    ortho_diff = np.minimum(ang_diff, np.abs(np.pi - ang_diff))
    ortho_mask = half_mask & (ortho_diff < np.deg2rad(15.0)) & (rr >= r1 * 0.65) & (rr <= r1 * 1.55)
    if not np.any(ortho_mask):
        return False, 0.0, 0.0, 0.0, snr1

    masked2 = np.where(ortho_mask, spec, 0.0)
    iy2, ix2 = np.unravel_index(int(np.argmax(masked2)), spec.shape)
    p2 = float(spec[iy2, ix2])
    snr2 = p2 / bg
    fx2, fy2 = float(ix2 - mid), float(iy2 - mid)
    r2 = float(np.hypot(fx2, fy2))

    # Check both peaks exceed threshold (plain paper has SNR ~ 2-4; grid paper has SNR ~ 12-120+)
    min_snr = min(snr1, snr2)
    if min_snr < 6.5:
        return False, 0.0, 0.0, 0.0, min_snr

    # Identify which axis is horizontal-lines (vertical freq) vs vertical-lines (horizontal freq)
    a1_deg = float(np.rad2deg(ang1)) % 180.0
    a2_deg = float(np.rad2deg(np.arctan2(fy2, fx2))) % 180.0
    # Horizontal-frequency peak (vertical grid lines) has angle near 0 or 180 deg
    d1_horiz = min(a1_deg, 180.0 - a1_deg)
    d2_horiz = min(a2_deg, 180.0 - a2_deg)
    if d1_horiz <= d2_horiz:
        # Peak 1 = vertical lines (x-pitch), Peak 2 = horizontal lines (y-pitch)
        pitch_x = (side / r1) * scale
        pitch_y = (side / r2) * scale
        tilt_deg = a1_deg if a1_deg <= 90.0 else a1_deg - 180.0
    else:
        pitch_x = (side / r2) * scale
        pitch_y = (side / r1) * scale
        tilt_deg = a2_deg if a2_deg <= 90.0 else a2_deg - 180.0

    # Handle case where grid frequency peak was 2nd harmonic (rare; check half-frequency)
    return True, tilt_deg, pitch_x, pitch_y, min_snr


def _track_axis_lines(
    sig: np.ndarray, pitch: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Track grid line x-positions across vertical strips of `sig` (shape H x W)."""
    h, w = sig.shape
    strip_half = max(18, int(round(pitch * 0.7)))
    step = max(16, int(round(pitch * 0.55)))
    s_mid = h // 2
    lo = int(w * 0.05)
    hi = int(w * 0.95)
    s_min = max(strip_half + 2, int(h * 0.08))
    s_max = min(h - strip_half - 2, int(h * 0.92))
    if s_max <= s_min + step:
        return None

    def profile(i: int) -> np.ndarray:
        prof = sig[i - strip_half : i + strip_half].mean(axis=0)
        return gaussian_filter1d(prof, max(1.2, pitch * 0.032))

    p_mid = profile(s_mid)
    min_dist = max(8, int(round(pitch * 0.72)))
    prom = max(0.06, float(np.percentile(p_mid[lo:hi], 90) - np.percentile(p_mid[lo:hi], 20)) * 0.28)
    peaks, _ = find_peaks(p_mid, distance=min_dist, prominence=prom)
    peaks = peaks[(peaks >= lo) & (peaks <= hi)].astype(np.float64)
    if len(peaks) < 6:
        return None

    # Regularize peaks: reject spurious outliers and fill occasional missed grid lines
    diffs = np.diff(peaks)
    med_p = float(np.median(diffs[(diffs > pitch * 0.75) & (diffs < pitch * 1.25)])) if np.any(
        (diffs > pitch * 0.75) & (diffs < pitch * 1.25)
    ) else pitch
    clean = [peaks[0]]
    for pk in peaks[1:]:
        gap = pk - clean[-1]
        if gap < med_p * 0.65:
            # Keep stronger peak
            if p_mid[int(round(pk))] > p_mid[int(round(clean[-1]))]:
                clean[-1] = pk
        elif gap <= med_p * 1.45:
            clean.append(pk)
        else:
            # Interpolate missed lines across gap
            n_steps = int(round(gap / med_p))
            for m in range(1, n_steps + 1):
                clean.append(clean[-1] + gap / n_steps)
    base = np.array(clean, dtype=np.float64)
    if len(base) < 6:
        return None

    win = max(6, int(round(med_p * 0.22)))
    offsets = np.arange(-win, win + 1)
    track: dict[int, np.ndarray] = {}

    for sign in (-1, 1):
        pos = base.copy()
        s_range = range(s_mid, s_min if sign < 0 else s_max, sign * step)
        for i in s_range:
            p = profile(i)
            locs = np.clip(np.rint(pos[:, None]).astype(int) + offsets[None, :], 0, w - 1)
            vals = p[locs]
            base_lvl = np.percentile(vals, 25, axis=1, keepdims=True)
            strength = np.maximum(vals - base_lvl, 0.0) ** 1.6
            ssum = strength.sum(axis=1)
            center = (locs * strength).sum(axis=1) / np.maximum(1e-6, ssum)
            dx = np.clip(center - pos, -med_p * 0.12, med_p * 0.12)
            # Smooth neighbor-median fallback when a line crosses a shadow/fold
            padded = np.pad(dx, (1, 1), mode="edge")
            med = np.median(padded[np.arange(len(dx))[:, None] + np.arange(3)], axis=1)
            dx = np.where(ssum > 0.12, dx, med)
            pos = pos + 0.80 * dx + 0.20 * med
            track[i] = pos

    s_arr = np.array(sorted(track.keys()), dtype=np.float64)
    V = np.array([track[int(i)] for i in s_arr], dtype=np.float64)
    V = gaussian_filter1d(V, 1.3, axis=0)
    return s_arr, V


def _fit_grid_on_raw(
    raw_rgb: np.ndarray,
) -> tuple[bool, np.ndarray | None, np.ndarray | None, int, int, float, float]:
    """Automatically detect grid intersections and fit Homography + smooth curvature residual on raw photo.

    Returns: (ok, H, err_grid, ny, nx, fft_snr, raw_angle_deg)
    """
    h, w = raw_rgb.shape[:2]
    # Downscale to ~1600px wide for fast, clean signal processing (scale back exactly to native px)
    work_w = min(w, 1600)
    ds = w / float(work_w)
    work_h = round(h / ds)
    work_img = cv2.resize(raw_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA) if ds > 1.02 else raw_rgb

    sig = _grid_signal(work_img)
    found, tilt_deg, pitch_x, pitch_y, snr = _detect_fft_grid(sig)
    if not found:
        return False, None, None, 0, 0, snr, 0.0

    # Deskew signal slightly so axis tracking is nearly horizontal/vertical
    M_rot = cv2.getRotationMatrix2D((work_w * 0.5, work_h * 0.5), tilt_deg, 1.0)
    sig_rot = cv2.warpAffine(sig, M_rot, (work_w, work_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    res_v = _track_axis_lines(sig_rot, pitch_x)
    res_h = _track_axis_lines(sig_rot.T, pitch_y)
    if res_v is None or res_h is None:
        return False, None, None, 0, 0, snr, tilt_deg

    sy, V = res_v
    sx, U = res_h
    ny, nx = U.shape[1], V.shape[1]
    if ny < 5 or nx < 5:
        return False, None, None, 0, 0, snr, tilt_deg

    Y, X = np.mgrid[0:ny, 0:nx]
    x = np.broadcast_to(V[len(sy) // 2][None, :], (ny, nx)).copy()
    y = np.broadcast_to(U[len(sx) // 2][:, None], (ny, nx)).copy()
    for _ in range(6):
        x = np.column_stack([np.interp(y[:, j], sy, V[:, j]) for j in range(nx)])
        y = np.vstack([np.interp(x[i, :], sx, U[:, i]) for i in range(ny)])

    # Map deskewed intersections back into full native raw_rgb coordinates
    M_inv = cv2.invertAffineTransform(M_rot)
    pts_rot = np.stack([x, y], axis=-1).reshape(-1, 2)
    pts_work = pts_rot @ M_inv[:, :2].T + M_inv[:, 2]
    Q_native = (pts_work * ds).astype(np.float64)
    P_grid = np.stack([X, Y], axis=-1).reshape(-1, 2).astype(np.float64)

    H, _ = cv2.findHomography(P_grid, Q_native, cv2.RANSAC, max(4.0, pitch_x * ds * 0.12))
    if H is None:
        return False, None, None, 0, 0, snr, tilt_deg

    pred = cv2.perspectiveTransform(P_grid[None], H)[0]
    err = (Q_native - pred).reshape(ny, nx, 2)
    # Clamp rare tracking outliers before spline fit
    lim = max(12.0, pitch_x * ds * 0.45)
    err = np.clip(err, -lim, lim)
    return True, H, err, ny, nx, snr, tilt_deg


def _compute_usable_bounds(
    warp_fn: Callable[[np.ndarray], np.ndarray],
    w: int,
    h: int,
    max_cols: int,
    max_rows: int,
    margin_frac: float = 0.04,
) -> tuple[float, float, float, float]:
    """Find largest axis-aligned grid box strictly inside the final canvas margins."""
    mx = max(32.0, w * margin_frac)
    my = max(32.0, h * margin_frac)

    # Probe dense grid to find valid interior region
    xs = np.linspace(-2.0, max_cols + 2.0, 120)
    ys = np.linspace(-2.0, max_rows + 2.0, 90)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    px = warp_fn(pts)
    inside = (
        (px[:, 0] >= mx) & (px[:, 0] <= w - mx) & (px[:, 1] >= my) & (px[:, 1] <= h - my)
    ).reshape(gx.shape)

    if not np.any(inside):
        return (1.0, float(max_cols - 1), 1.0, float(max_rows - 1))

    # Find largest inscribed rectangle inside boolean mask `inside` via histogram sweep
    best_area = 0.0
    best_rect = (0, 0, 0, 0)
    heights = np.zeros(inside.shape[1], dtype=int)
    for r in range(inside.shape[0]):
        heights = np.where(inside[r], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for c in range(inside.shape[1] + 1):
            cur_h = int(heights[c]) if c < inside.shape[1] else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                idx, hh = stack.pop()
                area = (c - idx) * hh
                if area > best_area:
                    best_area = area
                    best_rect = (idx, r - hh + 1, c - 1, r)
                start = idx
            stack.append((start, cur_h))

    c0, r0, c1, r1 = best_rect
    return (float(xs[c0]), float(xs[c1]), float(ys[r0]), float(ys[r1]))


def calibrate_paper(
    image_path: str | Path,
    transform: PhotoTransform | None = None,
) -> PaperCalibration:
    """Load, optionally transform, and automatically calibrate any notebook photo."""
    tf = transform or PhotoTransform()
    raw = load_paper_image(image_path)
    rh, rw = raw.shape[:2]

    # 1. Detect grid on full raw sheet first (maximum grid visibility & curvature accuracy)
    grid_ok, H, err, ny, nx, fft_snr, _ = _fit_grid_on_raw(raw)

    # 2. Apply photographic angle / keystone / crop / tone variations
    M_cam = _build_cam_homography(rw, rh, tf.angle_deg, tf.perspective_tilt[0], tf.perspective_tilt[1])
    crop = _resolve_crop(tf, M_cam, rw, rh)
    if (
        abs(tf.angle_deg) > 1e-4
        or abs(tf.perspective_tilt[0]) > 1e-5
        or abs(tf.perspective_tilt[1]) > 1e-5
    ):
        warped = cv2.warpPerspective(raw, M_cam, (rw, rh), flags=cv2.INTER_LANCZOS4)
    else:
        warped = raw

    x0, y0, x1, y1 = crop
    final_im = _apply_tone(warped[y0:y1, x0:x1], tf)
    fh, fw = final_im.shape[:2]

    if grid_ok and H is not None and err is not None:
        # Smooth curvature spline scaled to image resolution
        s_val = float(ny * nx) * ((rw / 4000.0) ** 2) * 0.45
        kx_deg = min(3, ny - 1)
        ky_deg = min(3, nx - 1)
        sf = [
            RectBivariateSpline(np.arange(ny), np.arange(nx), err[:, :, j], kx=kx_deg, ky=ky_deg, s=s_val)
            for j in (0, 1)
        ]

        def warp_grid(p: np.ndarray) -> np.ndarray:
            p = np.asarray(p, dtype=np.float64)
            gx_c = np.clip(p[:, 0], 0.0, float(nx - 1))
            gy_c = np.clip(p[:, 1], 0.0, float(ny - 1))
            xy = cv2.perspectiveTransform(p[None], H)[0]
            xy = xy + np.column_stack([s.ev(gy_c, gx_c) for s in sf])
            xy = cv2.perspectiveTransform(xy[None], M_cam)[0]
            return xy - np.array([x0, y0], dtype=np.float64)

        bounds = _compute_usable_bounds(warp_grid, fw, fh, nx - 1, ny - 1, margin_frac=0.04)
        gx0, gx1, gy0, gy1 = bounds
        # Measure cell pitch and net angle at center of usable area
        mc = np.array([[0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)]])
        p_c = warp_grid(mc)[0]
        p_x = warp_grid(mc + [[1.0, 0.0]])[0]
        p_y = warp_grid(mc + [[0.0, 1.0]])[0]
        cell_px_x = float(np.linalg.norm(p_x - p_c))
        cell_px_y = float(np.linalg.norm(p_y - p_c))
        cell_px = 0.5 * (cell_px_x + cell_px_y)
        net_angle = float(np.rad2deg(np.arctan2(p_x[1] - p_c[1], p_x[0] - p_c[0])))
        mode = "grid_detected"
        cols, rows = nx, ny
        warp_fn = warp_grid
    else:
        # Graceful fallback for plain / unlined / ruled-only paper
        cols = 34
        rows = max(16, int(round(cols * fh / fw)))
        margin = 0.045
        ox = fw * margin
        oy = fh * margin
        cell_px_x = (fw * (1.0 - 2 * margin)) / cols
        cell_px_y = (fh * (1.0 - 2 * margin)) / rows
        cell_px = 0.5 * (cell_px_x + cell_px_y)

        def warp_plain(p: np.ndarray) -> np.ndarray:
            p = np.asarray(p, dtype=np.float64)
            return np.column_stack([ox + p[:, 0] * cell_px_x, oy + p[:, 1] * cell_px_y])

        bounds = (0.0, float(cols), 0.0, float(rows))
        net_angle = float(tf.angle_deg)
        mode = "plain_paper"
        warp_fn = warp_plain

    optics = estimate_optics(
        final_im,
        cell_px=cell_px,
        warp_fn=warp_fn if mode == "grid_detected" else None,
        usable_bounds=bounds if mode == "grid_detected" else None,
    )

    return PaperCalibration(
        image=final_im,
        width=fw,
        height=fh,
        mode=mode,
        grid_cols=cols,
        grid_rows=rows,
        cell_px_x=cell_px_x,
        cell_px_y=cell_px_y,
        cell_px=cell_px,
        detected_angle_deg=net_angle,
        fft_snr=float(fft_snr),
        usable_bounds=bounds,
        optics=optics,
        _warp_impl=warp_fn,
    )
