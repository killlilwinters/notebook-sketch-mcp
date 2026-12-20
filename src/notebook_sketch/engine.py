"""Dual-medium (physical ballpoint pen + graphite pencil) procedural rendering engine."""

from __future__ import annotations

from pathlib import Path
import unicodedata

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

from notebook_sketch.calibration import PaperCalibration
from notebook_sketch.glyphs import FALLBACK_GLYPH, bezier_sample, get_allographs, get_glyph_table
from notebook_sketch.presets import (
    HANDWRITING_PRESETS,
    PEN_PRESETS,
    PENCIL_PRESETS,
    HandwritingPreset,
    PenPreset,
    PencilPreset,
)


_COMBINING_OVERLINES = {"\u0304", "\u0305"}


def parse_overbars(txt: str, extra_overbars: tuple[int, ...] = ()) -> tuple[str, set[int]]:
    """Parse inline Unicode combining overlines (\\u0304, \\u0305) and precomposed macrons without altering Cyrillic."""
    base_chars: list[str] = []
    bars: set[int] = set(extra_overbars)
    for ch in txt:
        if ch in _COMBINING_OVERLINES:
            if base_chars:
                bars.add(len(base_chars) - 1)
            continue
        decomp = unicodedata.normalize("NFD", ch)
        if len(decomp) > 1 and any(c in _COMBINING_OVERLINES for c in decomp[1:]):
            stripped = "".join(c for c in decomp if c not in _COMBINING_OVERLINES)
            base_ch = unicodedata.normalize("NFC", stripped)
            bars.add(len(base_chars))
            base_chars.append(base_ch)
        else:
            base_chars.append(ch)
    return "".join(base_chars), bars


class SketchEngine:
    """Renders organic ballpoint-pen and graphite-pencil geometry & text onto a calibrated notebook page."""

    def __init__(
        self,
        calibration: PaperCalibration,
        pen_preset: str | PenPreset | None = None,
        handwriting_style: str | HandwritingPreset = "slanted_hb",
        pencil_preset: str | PencilPreset | None = None,
        seed: int = 42,
    ):
        self.cal = calibration
        self.im = calibration.image
        self.h, self.w = calibration.height, calibration.width
        self.cell_px = calibration.cell_px
        self.px_scale = max(0.35, self.cell_px / 90.0)
        self.rng = np.random.default_rng(seed)

        self.hw: HandwritingPreset = (
            handwriting_style
            if isinstance(handwriting_style, HandwritingPreset)
            else HANDWRITING_PRESETS[handwriting_style]
        )
        if pen_preset is None:
            pen_preset = self.hw.pen_preset
        self.pen: PenPreset = (
            pen_preset if isinstance(pen_preset, PenPreset) else PEN_PRESETS[pen_preset]
        )
        p_name = pencil_preset if pencil_preset is not None else self.hw.pencil_preset
        self.pencil: PencilPreset = (
            p_name if isinstance(p_name, PencilPreset) else PENCIL_PRESETS[p_name]
        )
        self.glyphs = get_glyph_table(self.hw.glyph_variant)

        self.allographs = get_allographs(self.hw.glyph_variant)
        self._last_form = (None, -1)
        # Separate the writer's motor plan from the ink/graphite sampling.
        self.hand = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))

        # Physical media channels
        self.pen_layer = np.zeros((self.h, self.w), dtype=np.float32)
        self.groove_layer = np.zeros((self.h, self.w), dtype=np.float32)
        self.pencil_layer = np.zeros((self.h, self.w), dtype=np.float32)
        self.eraser_layer = np.zeros((self.h, self.w), dtype=np.float32)

        # Semantic masks for strict geometry-vs-text overlap checks regardless of chosen media
        self.geom_mask = np.zeros((self.h, self.w), dtype=np.float32)
        self.text_mask = np.zeros((self.h, self.w), dtype=np.float32)

    def warp(self, pts: np.ndarray) -> np.ndarray:
        return self.cal.warp(pts)

    def _noise1(self, n: int, run: float) -> np.ndarray:
        k = max(3, int(n / max(run, 1.0)) + 2)
        return CubicSpline(np.linspace(0.0, 1.0, k), self.rng.standard_normal(k))(
            np.linspace(0.0, 1.0, n)
        )

    def _deposit(self, xy: np.ndarray, gain: np.ndarray, rad: float, layer: np.ndarray) -> None:
        xx, yy = np.floor(xy).astype(int).T
        pad = int(np.ceil(rad * 4.0)) + 8
        l = max(0, int(xx.min()) - pad)
        r = min(self.w, int(xx.max()) + pad + 2)
        t = max(0, int(yy.min()) - pad)
        b = min(self.h, int(yy.max()) + pad + 2)
        if r <= l or b <= t:
            return
        # Clip indices to canvas cleanly if a stroke grazes near edge
        valid = (xx >= l) & (xx < r - 1) & (yy >= t) & (yy < b - 1)
        if not np.any(valid):
            return
        xx, yy = xx[valid], yy[valid]
        xy_v = xy[valid]
        g_v = gain[valid] if len(gain) == len(valid) else np.full(len(xx), float(gain[0]))

        Z = np.zeros((b - t, r - l), dtype=np.float32)
        dx, dy = xy_v.T - [xx, yy]
        for i, j, c in (
            (0, 0, (1.0 - dx) * (1.0 - dy)),
            (0, 1, (1.0 - dx) * dy),
            (1, 0, dx * (1.0 - dy)),
            (1, 1, dx * dy),
        ):
            np.add.at(Z, (yy + j - t, xx + i - l), (g_v * c).astype(np.float32))
        if rad > 0.15:
            Z = cv2.GaussianBlur(Z, (0, 0), rad)
        layer[t:b, l:r] += Z

    # =========================================================================
    # PHYSICAL BALLPOINT PEN STROKES
    # =========================================================================

    def pen_stroke(
        self,
        points: np.ndarray | list,
        force: float = 1.0,
        width: float = 1.0,
        wobble_scale: float = 1.0,
        pool_start: bool = True,
        pool_end: bool = True,
        allow_skips: bool = True,
        semantic: str = "geom",
    ) -> None:
        rng = self.rng
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) < 2:
            return
        dd = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        L = float(dd[-1])
        if L < 1e-4:
            return
        n = max(18, int(L * 200 * self.px_scale))
        s = np.linspace(0.0, L, n)
        p = np.column_stack([np.interp(s, dd, v) for v in pts.T])
        q = self.warp(p)

        tangent = np.gradient(q, axis=0)
        tangent /= np.maximum(1e-4, np.linalg.norm(tangent, axis=1)[:, None])
        norm = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)

        # Compare tangents either side of the ball contact patch. Sharp
        # reversals slow the hand and leave more paste per unit distance.
        span = max(1, round(5 * self.px_scale))
        idx = np.arange(n)
        turn = np.linalg.norm(tangent[np.minimum(idx+span, n-1)] -
                              tangent[np.maximum(idx-span, 0)], axis=1) / 2
        down = tangent[:, 1] if semantic == "text" else np.zeros(n)
        speed = np.clip(1 - .16 * down - .55 * turn, .43, 1.25)

        wobble = wobble_scale * self.px_scale * (
            self._noise1(n, 210 * self.px_scale) * min(1.85, L * 0.42)
            + self._noise1(n, 64 * self.px_scale) * 0.44
            + self._noise1(n, 16 * self.px_scale) * 0.14
        )
        q = q + norm * wobble[:, None]

        d_start = s * self.cell_px
        d_end = (L - s) * self.cell_px

        mech_press = force * rng.uniform(0.90, 1.12) * np.clip(
            1.0 + self._noise1(n, 180 * self.px_scale) * 0.14 + self._noise1(n, 45 * self.px_scale) * 0.06,
            0.62,
            1.40,
        )
        mech_press *= 1 + self.hw.downstroke * down + .24 * turn
        taper = None
        if semantic == "text":
            width *= self.hw.lettering_width
            mech_press *= 1 - .28 * np.exp(-d_end / (4.0 * self.px_scale))
            if self.hw.lift_taper:
                # Short ticks and dots need a full contact patch in the middle.
                # Limit taper length by the available travel on each side.
                reach = min(7 * self.px_scale, d_start[-1] * .18)
                lift = .72 * np.exp(-d_start / reach) + np.exp(-d_end / reach)
                taper = self.hw.lift_taper * np.clip(lift + .26 * np.maximum(-down, 0), 0, 1)
                mech_press *= 1 - taper
        # Mechanical paper indentation groove
        self._deposit(q, 0.76 * self.px_scale * width * mech_press, 1.65 * self.px_scale, self.groove_layer)

        end_pool = np.ones(n)
        if pool_start:
            end_pool *= (
                1.0
                + 0.48 * np.exp(-d_start / (3.2 * self.px_scale))
                - 0.40 * np.exp(-((d_start - 5.0 * self.px_scale) / (3.0 * self.px_scale)) ** 2)
            )
        if pool_end:
            end_pool *= 1.0 + 0.42 * np.exp(-d_end / (3.6 * self.px_scale))

        ink_flow = np.clip(
            1.0
            + self._noise1(n, 145 * self.px_scale) * 0.20
            + self._noise1(n, 34 * self.px_scale) * 0.10
            + self._noise1(n, 9 * self.px_scale) * 0.07
            + .56 * (1 / speed - 1),
            0.42,
            1.65,
        )

        if allow_skips and L > .23:
            n_skips = int(rng.poisson(min(3.0, L * 0.18)))
            for _ in range(n_skips):
                c_idx = rng.choice(n, p=speed**4 / np.sum(speed**4))
                w_idx = rng.uniform(2.5, 8.0) * self.px_scale
                depth = rng.uniform(0.22, 0.48)
                ink_flow *= 1.0 - depth * np.exp(-0.5 * ((np.arange(n) - c_idx) / w_idx) ** 2)

        ink_press = mech_press * end_pool * ink_flow

        base_r = self.pen.tip_radius * width * self.px_scale * rng.uniform(0.95, 1.05)
        rad_arr = (
            base_r
            * (1.0 + self._noise1(n, 95 * self.px_scale) * 0.08)
            * np.sqrt(np.clip(mech_press / max(force, 0.1), 0.75, 1.35))
        )
        if taper is not None:
            rad_arr *= 1 - .65 * taper
        rail_strength = rng.uniform(0.10, 0.28)
        sem_layer = self.geom_mask if semantic == "geom" else self.text_mask

        for k in range(6):
            off = (k - 2.5) / 2.5
            rail_w = 1.0 + rail_strength * (off * off - 0.45)
            fil_mod = np.maximum(
                0.20,
                1.0
                + self._noise1(n, 28 * self.px_scale) * 0.16
                + self._noise1(n, 8 * self.px_scale) * 0.12,
            )
            a = off * rad_arr * 0.80 + self._noise1(n, 42 * self.px_scale) * 0.16 * self.px_scale
            trail = q + a[:, None] * norm
            gain = 0.59 * self.px_scale * width * ink_press * rail_w * fil_mod * rng.uniform(0.90, 1.10)
            self._deposit(trail, gain, 0.55 * self.px_scale, self.pen_layer)
            if k in (1, 4):
                self._deposit(trail, gain * 0.5, 0.55 * self.px_scale, sem_layer)

        # Deposit one bead per tight bend, not one per path sample.
        peaks = np.flatnonzero((turn[1:-1] > .54) & (turn[1:-1] > turn[:-2])
                               & (turn[1:-1] >= turn[2:])) + 1
        if len(peaks):
            beads = turn[peaks] * force * width * self.px_scale**2 * 3.2
            self._deposit(q[peaks], beads, 1.18 * self.px_scale, self.pen_layer)
        if pool_start and rng.uniform() < 0.78:
            pt0 = q[0:1] + rng.normal(0, 0.35 * self.px_scale, (1, 2))
            self._deposit(pt0, np.array([rng.uniform(1.1, 2.0) * force * self.px_scale**2]), 1.05 * self.px_scale, self.pen_layer)
        if pool_end and rng.uniform() < 0.72:
            pt1 = q[-1:] + rng.normal(0, 0.35 * self.px_scale, (1, 2))
            self._deposit(pt1, np.array([rng.uniform(0.9, 1.7) * force * self.px_scale**2]), 0.98 * self.px_scale, self.pen_layer)

    # =========================================================================
    # GRAPHITE PENCIL STROKES
    # =========================================================================

    def pencil_stroke(
        self,
        points: np.ndarray | list,
        force: float = 1.18,
        width: float = 1.0,
        manual: bool = True,
        layer: np.ndarray | None = None,
        semantic: str = "text",
    ) -> None:
        rng = self.rng
        target = self.pencil_layer if layer is None else layer
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) < 2:
            return
        dd = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        L = float(dd[-1])
        if L < 1e-4:
            return
        n = max(12, int(L * 185 * self.px_scale))
        s = np.linspace(0.0, L, n)
        p = np.column_stack([np.interp(s, dd, v) for v in pts.T])
        q = self.warp(p)

        tangent = np.gradient(q, axis=0)
        tangent /= np.maximum(1e-4, np.linalg.norm(tangent, axis=1)[:, None])
        norm = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)

        d = np.minimum(s, L - s) * self.cell_px
        wobble = self.px_scale * (
            self._noise1(n, 240 * self.px_scale) * min(1.05, L * 0.34)
            + self._noise1(n, 68 * self.px_scale) * 0.34
            + self._noise1(n, 16 * self.px_scale) * 0.15
        )
        q = q + norm * wobble[:, None]

        end = 1.0 + 0.22 * np.exp(-d / (12.0 * self.px_scale))
        pressure = (
            force
            * end
            * rng.uniform(0.88, 1.12)
            * np.clip(
                1.0
                + self._noise1(n, 190 * self.px_scale) * 0.115
                + self._noise1(n, 32 * self.px_scale) * 0.05,
                0.55,
                1.48,
            )
        )
        if manual:
            pressure *= np.minimum(1.0, 0.44 + d / (9.0 * self.px_scale))

        lead_r = self.pencil.lead_radius * self.px_scale
        radius = (
            width
            * rng.uniform(0.91, 1.11)
            * (lead_r + self._noise1(n, 105 * self.px_scale) * 0.22 * self.px_scale)
            * np.sqrt(pressure / max(force, 0.1))
        )

        gain_scale = 0.47 * self.px_scale
        blur_r = 0.62 * self.px_scale
        sem_layer = None if layer is not None else (self.geom_mask if semantic == "geom" else self.text_mask)
        for k in range(10):
            off = (k - 4.5) / 4.5
            a = (
                off * radius
                + self._noise1(n, 52 * self.px_scale) * 0.27 * self.px_scale
                + self._noise1(n, 7 * self.px_scale) * 0.14 * self.px_scale
            )
            trail = q + a[:, None] * norm
            heads = np.ones(n)
            heads[: rng.integers(0, 4)] = 0
            heads[n - rng.integers(0, 5) :] = 0
            gain = (
                gain_scale
                * width
                * pressure
                * heads
                * (1.14 - 0.43 * off * off)
                * rng.uniform(0.77, 1.19)
                * np.maximum(0.1, 1.0 + self._noise1(n, 9 * self.px_scale) * 0.19)
            )
            self._deposit(trail, gain, blur_r, target)
            if sem_layer is not None and k in (2, 7):
                self._deposit(trail, gain * 0.5, blur_r, sem_layer)

    def _draw_stroke(self, points, medium: str, force: float = 1.0, width: float = 1.0,
                     wobble_scale: float = 1.0, semantic: str = "geom", **kwargs) -> None:
        if medium == "pen":
            self.pen_stroke(points, force=force, width=width, wobble_scale=wobble_scale, semantic=semantic, **kwargs)
        else:
            self.pencil_stroke(points, force=force * 1.12, width=width, manual=(semantic == "text"), semantic=semantic)

    # =========================================================================
    # HIGH-LEVEL GEOMETRY PRIMITIVES (Supports both 'pen' and 'pencil')
    # =========================================================================

    def draw_circle(
        self, cx: float, cy: float, r: float, medium: str = "pencil", force: float = 1.0, width: float = 1.0
    ):
        """Draw organic freehand circle with natural 4-10mm loop closure; returns boundary_at(angle) fn."""
        rng = self.rng
        # Keep logic inversion bubbles circular. Larger loops show wrist habits.
        sketch = r >= 0.6
        roughness = self.hw.circle_roughness if sketch else 0.48
        stretch = self.hw.circle_stretch if sketch else 1.0
        ecc = stretch + rng.uniform(-.027, .027) * roughness
        tilt = rng.uniform(-.48, -.14) if stretch > 1 else rng.uniform(0, np.pi)
        if sketch:
            force *= self.hw.sketch_pressure
        h2_a, h2_p = rng.uniform(0.015, 0.030), rng.uniform(0.0, 2 * np.pi)
        h3_a, h3_p = rng.uniform(0.011, 0.025), rng.uniform(0.0, 2 * np.pi)
        h4_a, h4_p = rng.uniform(0.006, 0.014), rng.uniform(0.0, 2 * np.pi)
        h5_a, h5_p = rng.uniform(0.004, 0.009), rng.uniform(0.0, 2 * np.pi)

        def eval_pt(th: np.ndarray) -> np.ndarray:
            rr = r * (
                1.0
                + roughness * h2_a * np.cos(2 * th + h2_p)
                + roughness * h3_a * np.cos(3 * th + h3_p)
                + roughness * h4_a * np.cos(4 * th + h4_p)
                + roughness * h5_a * np.cos(5 * th + h5_p)
            )
            lx = rr * np.cos(th) * ecc
            ly = rr * np.sin(th) / ecc
            ct, st = np.cos(tilt), np.sin(tilt)
            return np.column_stack([cx + lx * ct - ly * st, cy + lx * st + ly * ct])

        direction = -1.0 if rng.uniform() < 0.75 else 1.0
        t0 = rng.uniform(-2.4, -0.9)
        overlap = rng.uniform(0.24, 0.50)
        th = np.linspace(t0, t0 + direction * (2 * np.pi + overlap), 220)
        pts = eval_pt(th)
        u = np.linspace(0.0, 1.0, len(th))
        shift_std = min(0.068, max(0.004, r * 0.025))
        closure_shift = np.array([rng.normal(0, shift_std), rng.normal(0, shift_std)])
        pts = pts + (u**2.2)[:, None] * closure_shift[None, :]
        wob = 0.95 if r >= 0.6 else 0.35
        self._draw_stroke(pts, medium=medium, force=force, width=width, wobble_scale=wob, semantic="geom")

        def boundary_at(alpha: float) -> np.ndarray:
            ths = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
            p = eval_pt(ths)
            ang = np.arctan2(p[:, 1] - cy, p[:, 0] - cx)
            diff = np.abs(np.arctan2(np.sin(ang - alpha), np.cos(ang - alpha)))
            return p[int(np.argmin(diff))]

        return boundary_at

    def draw_rect(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        medium: str = "pencil",
        rounded: bool = False,
        force: float = 1.02,
        width: float = 1.0,
    ):
        """Draw organic hand-drawn rectangle or rounded box; returns boundary_at(angle) fn."""
        rng = self.rng
        cx = cx + rng.normal(0, 0.018)
        cy = cy + rng.normal(0, 0.018)
        w = w + rng.normal(0, 0.03)
        h = h + rng.normal(0, 0.03)
        x0, x1 = cx - w / 2.0, cx + w / 2.0
        y0, y1 = cy - h / 2.0, cy + h / 2.0

        if rounded:
            cr = min(w, h) * 0.22
            pts = []
            corners = [
                (x1 - cr, y0 + cr, -np.pi / 2, 0.0),
                (x1 - cr, y1 - cr, 0.0, np.pi / 2),
                (x0 + cr, y1 - cr, np.pi / 2, np.pi),
                (x0 + cr, y0 + cr, np.pi, 1.5 * np.pi),
            ]
            for ccx, ccy, a0, a1 in corners:
                th = np.linspace(a0, a1, 16)
                pts.append(np.column_stack([ccx + cr * np.cos(th), ccy + cr * np.sin(th)]))
            poly = np.vstack(pts + [pts[0][:4]])
            self._draw_stroke(poly, medium=medium, force=force, width=width, wobble_scale=0.85, semantic="geom")
        else:
            over = 0.055
            edges = [
                ((x0, y0), (x1, y0)),
                ((x1, y0), (x1, y1)),
                ((x1, y1), (x0, y1)),
                ((x0, y1), (x0, y0)),
            ]
            for a, b in edges:
                a_arr, b_arr = np.array(a, float), np.array(b, float)
                t = (b_arr - a_arr) / np.linalg.norm(b_arr - a_arr)
                v = np.array([-t[1], t[0]])
                off = rng.normal(0, 0.015)
                p = a_arr + v * (off + rng.normal(0, 0.012)) - t * max(0.02, rng.normal(over, 0.022))
                q = b_arr + v * (off + rng.normal(0, 0.012)) + t * max(0.02, rng.normal(over * 0.8, 0.022))
                self._draw_stroke([p, q], medium=medium, force=force, width=width, wobble_scale=0.72, semantic="geom")

        def boundary_at(alpha: float) -> np.ndarray:
            ca, sa = np.cos(alpha), np.sin(alpha)
            tx = (w / 2.0) / abs(ca) if abs(ca) > 1e-6 else 1e9
            ty = (h / 2.0) / abs(sa) if abs(sa) > 1e-6 else 1e9
            t_hit = min(tx, ty)
            return np.array([cx + t_hit * ca, cy + t_hit * sa], dtype=np.float64)

        return boundary_at

    def draw_line(
        self,
        p0,
        p1,
        medium: str = "pencil",
        force: float = 1.0,
        width: float = 0.96,
        bow: float = 0.0,
        over: float = 0.03,
    ) -> np.ndarray:
        rng = self.rng
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        vec = b - a
        dist = float(np.linalg.norm(vec))
        if dist < 1e-4:
            return np.vstack([a, b])
        t_dir = vec / dist
        n_dir = np.array([-t_dir[1], t_dir[0]])

        start = a - t_dir * rng.uniform(-0.02, over) + n_dir * rng.normal(0, 0.014 if medium == "pencil" else 0.020)
        end = b + t_dir * rng.uniform(-0.02, over) + n_dir * rng.normal(0, 0.014 if medium == "pencil" else 0.020)
        t = np.linspace(0.0, 1.0, max(26, int(dist * 12)))
        bow_std = 0.012 if medium == "pencil" else 0.050
        wave_std = 0.008 if medium == "pencil" else 0.022
        actual_bow = bow + rng.normal(0, bow_std) * min(dist, 9.0) / 7.5
        s_wave = rng.normal(0, wave_std) * min(dist, 9.0) / 7.5
        lat = 4.0 * t * (1.0 - t) * actual_bow + np.sin(2.0 * np.pi * t) * s_wave
        pts = (1.0 - t)[:, None] * start + t[:, None] * end + lat[:, None] * n_dir
        self._draw_stroke(pts, medium=medium, force=force, width=width, wobble_scale=0.65 if medium == "pencil" else 0.90, semantic="geom")
        return pts

    def draw_arrow(
        self,
        p0,
        p1,
        medium: str = "pencil",
        directed: bool = True,
        force: float = 1.0,
        width: float = 0.96,
        head_len: float = 0.50,
        head_angle_deg: float = 23.0,
        bow: float = 0.0,
    ) -> np.ndarray:
        rng = self.rng
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        vec = b - a
        dist = float(np.linalg.norm(vec))
        t_dir = vec / max(dist, 1e-6)
        n_dir = np.array([-t_dir[1], t_dir[0]])

        start = a + t_dir * rng.uniform(-0.04, 0.06) + n_dir * rng.normal(0, 0.022)
        end = b - t_dir * rng.uniform(0.01, 0.06) + n_dir * rng.normal(0, 0.022)
        t = np.linspace(0.0, 1.0, max(28, int(dist * 12)))
        force *= self.hw.sketch_pressure
        actual_bow = bow + rng.normal(0, 0.052) * min(dist, 9.0) / 7.5
        s_wave = rng.normal(0, 0.022) * min(dist, 9.0) / 7.5
        lat = 4.0 * t * (1.0 - t) * actual_bow + np.sin(2.0 * np.pi * t) * s_wave
        pts = (1.0 - t)[:, None] * start + t[:, None] * end + lat[:, None] * n_dir
        self._draw_stroke(pts, medium=medium, force=force, width=width, wobble_scale=0.92, semantic="geom")

        if directed and len(pts) >= 5:
            tip_dir = pts[-1] - pts[-5]
            tip_dir /= max(1e-6, float(np.linalg.norm(tip_dir)))
            tip_n = np.array([-tip_dir[1], tip_dir[0]])
            tip = pts[-1]

            head_angle_deg += self.hw.arrow_spread_deg
            head_len *= self.hw.arrow_scale
            ang1 = np.deg2rad(head_angle_deg + rng.uniform(-3.8, 4.2))
            ang2 = np.deg2rad(head_angle_deg + rng.uniform(-3.8, 4.2))
            l1 = head_len * rng.uniform(0.88, 1.14)
            l2 = head_len * rng.uniform(0.88, 1.14)
            w1 = tip - l1 * np.cos(ang1) * tip_dir + l1 * np.sin(ang1) * tip_n + rng.normal(0, 0.022, 2)
            w2 = tip - l2 * np.cos(ang2) * tip_dir - l2 * np.sin(ang2) * tip_n + rng.normal(0, 0.022, 2)
            m1 = 0.5 * (w1 + tip) + rng.normal(0, 0.016, 2)
            m2 = 0.5 * (w2 + tip) + rng.normal(0, 0.016, 2)
            apex1 = tip + rng.normal(0, 0.014, 2)
            apex2 = tip + rng.normal(0, 0.014, 2)

            if medium == "pen":
                self.pen_stroke([w1, m1, apex1], force=force * 1.12, width=width, wobble_scale=0.38, pool_start=False, pool_end=True, allow_skips=False, semantic="geom")
                self.pen_stroke([apex2, m2, w2], force=force * 1.10, width=width * 0.98, wobble_scale=0.38, pool_start=True, pool_end=False, allow_skips=False, semantic="geom")
                tip_px = self.warp(tip[None])
                self._deposit(tip_px, np.array([1.45 * force]), 1.15 * self.px_scale, self.pen_layer)
            else:
                self.pencil_stroke([w1, m1, apex1], force=force * 1.15, width=width, manual=True, semantic="geom")
                self.pencil_stroke([apex2, m2, w2], force=force * 1.12, width=width, manual=True, semantic="geom")
        return pts

    def draw_dot(self, x: float, y: float, medium: str = "pencil", radius: float = 0.12) -> None:
        th = np.linspace(self.rng.uniform(-1.0, 1.0), np.pi * 6.5, 90)
        r = np.linspace(0.015, radius, len(th)) * (1.0 + 0.045 * self._noise1(len(th), 6.0))
        pts = np.column_stack((x + r * np.cos(th), y + 1.05 * r * np.sin(th)))
        if medium == "pencil":
            self.pencil_stroke(pts, force=1.42, width=0.72, manual=False, semantic="geom")
        else:
            self._draw_stroke(pts, medium=medium, force=1.25, width=0.80, wobble_scale=0.25, semantic="geom")

    def draw_logic_gate(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        gate_type: str,
        geom_medium: str = "pencil",
        text_medium: str = "pen",
    ) -> None:
        """Draw IEC/GOST rectangular logic gate (AND, OR, NOT, XOR, NAND, NOR) with optional inversion bubble."""
        gtype = gate_type.upper()
        sym_map = {"AND": "&", "NAND": "&", "OR": "1", "NOR": "1", "NOT": "1", "XOR": "=1"}
        symbol = sym_map.get(gtype, gtype)
        self.draw_rect(cx, cy, w, h, medium=geom_medium, rounded=False, force=1.06, width=1.02)
        t_size = min(1.06, h * 0.42) if h > 2.0 else min(0.82, h * 0.54)
        y_sym = (cy - h / 2.0 + t_size + 0.34) if h > 2.0 else (cy + t_size * 0.40)
        self.draw_text(symbol, cx, y_sym, height=t_size, align="center", medium=text_medium, force=1.30)
        if gtype in ("NOT", "NAND", "NOR"):
            bx = cx + w / 2.0 + 0.20
            self.draw_circle(bx, cy, 0.19, medium=geom_medium, force=1.08, width=0.95)

    # =========================================================================
    # HANDWRITTEN TEXT (Supports 'pencil' or 'pen', rotation, fit, overbars)
    # =========================================================================

    def measure_text(self, txt: str, height: float = 0.70) -> float:
        clean_txt, _ = parse_overbars(txt)
        unit = height * 0.94 * self.hw.aspect
        widths = [self.glyphs.get(c, FALLBACK_GLYPH)[0] for c in clean_txt]
        return unit * (sum(widths) + self.hw.spacing * max(0, len(clean_txt) - 1))

    def _choose_form(self, ch: str):
        """Sample a writer's preferred shape, excluding the last adjacent form."""
        options = self.allographs.get(ch, (FALLBACK_GLYPH,))
        prev, index = self._last_form
        if len(options) == 1:
            chosen = 0
        elif ch == prev:
            chosen = int(self.hand.integers(len(options) - 1))
            chosen += int(chosen >= index)
        elif self.hand.random() < self.hw.preferred_form:
            chosen = 0
        else:
            chosen = int(self.hand.integers(1, len(options)))
        self._last_form = (ch, chosen)
        return options[chosen]

    def _letter_paths(self, ch, parts, amplitude):
        """Bend all strokes of a letter in a shared smooth displacement field."""
        rng = self.hand
        bend, twist = rng.normal(0, .028 * amplitude, 2)
        for path in parts:
            controls = [
                np.asarray(cmd) + rng.normal(0, .015 * amplitude, len(cmd))
                for cmd in path
            ]
            v = bezier_sample(controls)
            u, t = v.T
            u += bend * np.sin(np.pi * t)
            t += twist * np.sin(4 * u)
            # Stop just short of closing some loops, follow through on others.
            if len(v) >= 3 and ch in "oad0QOоаОбв" and np.linalg.norm(v[0] - v[-1]) < .2:
                v[-1] += rng.uniform(-.055, .055) * amplitude * (v[-1] - v[-3]) / max(
                    .001, np.linalg.norm(v[-1] - v[-3])
                )
            elif self.hw.join_probability and ch.isalpha() and np.ptp(t) > .34:
                if rng.random() < .27 * amplitude and t[0] < .6:
                    v = np.vstack([v[0] + [-.045, .047], v[0] + [-.02, .006], v])
                if rng.random() < .39 * amplitude and .88 < t[-1] < 1.1:
                    v = np.vstack([v, v[-1] + [.025, .009], v[-1] + [.081, -.043]])
            yield v

    def draw_text(
        self,
        txt: str,
        x: float,
        y: float,
        height: float = 0.70,
        fit: float | None = None,
        align: str = "left",
        angle_deg: float = 0.0,
        medium: str = "pen",
        force: float | None = None,
        width: float = 0.95,
        overbars: tuple[int, ...] = (),
    ) -> float:
        clean, bars = parse_overbars(txt, tuple(overbars))
        if not clean:
            return 0.0
        rng = self.hand
        hw = self.hw
        amp = hw.jitter_scale
        pressure = hw.stroke_force if force is None else force
        forms = [self._choose_form(c) for c in clean]
        # Normalize *after* varying advances. Measurement, anchoring and fit
        # then agree even when a wide alternate replaces a narrow glyph.
        n = len(clean)
        widths = np.array([w for w, _ in forms]) * (1 + amp * rng.uniform(-.15, .15, n))
        cluster = np.cos(np.arange(n) * 2.35 + rng.uniform(0, 6.28))
        gaps = hw.spacing * (1 + amp * (.22 * cluster + rng.uniform(-hw.gap_jitter, hw.gap_jitter, n)))
        for i, ch in enumerate(clean[1:]):
            if ch.isupper() or not ch.isalnum():
                gaps[i] += .045
            if not hw.join_probability:
                # Leave air between detached stems, especially narrow digits.
                gaps[i] = max(gaps[i], .13)
                if clean[i] in "(→" or (clean[i].isdigit() and ch.isdigit()):
                    gaps[i] += .115
            if clean[i] in "¬Q" or (ch.isdigit() and clean[i].isupper()):
                gaps[i] += .14
        gaps[-1] = 0
        total = fit or self.measure_text(txt, height)
        unit = total / (widths.sum() + gaps.sum())
        cur = {"center": -.5, "right": -1.0}.get(align, 0.0) * total
        rad = np.deg2rad(angle_deg)
        rotation = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]])

        def write(points, weight=1.0, thickness=1.0):
            path = np.asarray(points) @ rotation + [x, y]
            self._draw_stroke(path, medium, pressure * weight, width * thickness,
                              wobble_scale=.45, semantic="text")

        slant = rng.uniform(*hw.slant_range)
        phase = rng.uniform(0, 2 * np.pi)
        drift_phase = rng.uniform(0, 2 * np.pi)
        previous = None
        for i, (ch, (w, parts)) in enumerate(zip(clean, forms)):
            if i == 0 or clean[i-1].isspace():
                rate = 2 * np.pi / rng.uniform(4.5, 9.8)
            phase += rate
            wave = np.sin(phase)
            sx = unit * widths[i] / w
            sy = height * (1 + amp * (.032 * wave + rng.uniform(-.093, .093)))
            if ch.islower():
                sy *= hw.lowercase_scale
            drift = .55 * np.sin(drift_phase + i * .28)
            baseline = height * (hw.baseline_wave * (wave + drift) + amp * rng.uniform(-.052, .052))
            shear = slant + amp * (.042 * np.cos(phase) + rng.uniform(-.096, .096))
            tilt = rng.normal(0, .044 * amp)
            paths = []
            for v in self._letter_paths(ch, parts, amp):
                px = cur + sx * (v[:, 0] + shear * (1 - v[:, 1]))
                py = baseline + sy * (v[:, 1] - 1 + tilt * v[:, 0])
                paths.append(np.column_stack([px, py]))
            if paths:
                ink = np.vstack(paths)
                if (hw.join_probability and previous is not None and ch.islower() and clean[i-1].islower()
                        and rng.random() < hw.join_probability):
                    # Join only neighboring lower bowls with a light return stroke.
                    start = previous[np.argmax(previous[:, 0] + .38 * previous[:, 1])]
                    end = ink[np.argmin(ink[:, 0] - .22 * ink[:, 1])]
                    if 0 < end[0] - start[0] < height * .48 and abs(start[1]-end[1]) < height * .32:
                        write([start, (start + end) / 2 + [0, height * .048], end], .28, .46)
                for path in paths:
                    write(path, .88 if medium == "pen" else 1 / 1.12)
                if i in bars:
                    top = ink[:, 1].min() - .20 * height
                    left, right = ink[:, 0].min(), ink[:, 0].max()
                    write([[left, top], [right, top + rng.normal(0, height * .027)]], .93, .93)
                previous = ink
            else:
                previous = None
            cur += unit * (widths[i] + gaps[i])
        return float(total)

    def add_eraser_smudge(self, p0, p1) -> None:
        self.pencil_stroke([p0, p1], force=0.62, width=0.92, manual=False, layer=self.eraser_layer)

    # =========================================================================
    # OVERLAP VERIFICATION & PHOTOREALISTIC COMPOSITING
    # =========================================================================

    def check_overlap(self, margin_cells: float = 0.12) -> dict:
        margin_px = max(4, int(round(margin_cells * self.cell_px)))
        g_bin = (self.geom_mask > 0.08).astype(np.uint8)
        t_bin = (self.text_mask > 0.06).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1, 2 * margin_px + 1))
        g_dil = cv2.dilate(g_bin, kernel)
        raw_touch = int((g_bin & t_bin).sum())
        margin_ov = int((g_dil & t_bin).sum())
        return {
            "margin_cells": round(margin_cells, 3),
            "margin_px": margin_px,
            "raw_touch_px": raw_touch,
            "margin_overlap_px": margin_ov,
            "zero_overlap": raw_touch == 0 and margin_ov == 0,
        }

    def _blur(self, a: np.ndarray, s: float) -> np.ndarray:
        return cv2.GaussianBlur(a, (0, 0), s) if s > 0.08 else a

    def _field(self, spacing: float) -> np.ndarray:
        return cv2.resize(
            self.rng.standard_normal(
                (max(2, round(self.h / spacing)), max(2, round(self.w / spacing))), dtype=np.float32
            ),
            (self.w, self.h),
            interpolation=cv2.INTER_CUBIC,
        )

    def _haze(self, a: np.ndarray, s: float) -> np.ndarray:
        return cv2.resize(
            self._blur(cv2.resize(a, (max(2, self.w // 4), max(2, self.h // 4)), interpolation=cv2.INTER_AREA), s / 4.0),
            (self.w, self.h),
            interpolation=cv2.INTER_CUBIC,
        )

    def composite(self) -> Image.Image:
        """Composite groove embossing, graphite pencil, and ballpoint ink matched to measured camera optics."""
        h, w = self.h, self.w
        im_f = self.im.astype(np.float32)
        lum = im_f.mean(axis=2)
        opt = self.cal.optics

        high_fine = lum - self._blur(lum, 2.2 * self.px_scale)
        high_med = lum - self._blur(lum, 5.2 * self.px_scale)
        grain = self._field(1.0)
        grain2 = self._field(2.0)

        out = im_f.copy()

        # ---- 1. MECHANICAL PAPER INDENTATION GROOVE (Directional Emboss aligned to estimated lighting) ----
        if float(self.groove_layer.max()) > 1e-4:
            lx, ly = opt.lighting_vector
            g_sigma = (1.95 if opt.is_dim_photo else 1.65) * self.px_scale
            groove_h = np.tanh(self._blur(self.groove_layer, g_sigma) * 0.65)
            gx = cv2.Sobel(groove_h, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            gy = cv2.Sobel(groove_h, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            slope = (gx * lx + gy * ly) * (2.6 * self.px_scale)
            emboss = np.where(
                slope >= 0.0,
                self.pen.groove_light * np.tanh(slope * 2.4),
                self.pen.groove_dark * np.tanh(slope * 2.4),
            ) - self.pen.groove_ao * groove_h
            emboss = self._blur(emboss, max(0.75, opt.psf_sigma * 0.95))
            out = out * (1.0 + emboss[:, :, None])

        # ---- 2. GRAPHITE PENCIL LAYER ----
        if float(self.pencil_layer.max()) > 1e-4 or float(self.eraser_layer.max()) > 1e-4:
            tooth_gain = 0.044 if opt.is_dim_photo else 0.032
            tooth = np.clip(
                0.994 + high_fine * tooth_gain + grain * 0.295 + self._field(1.85) * 0.222 + self._field(4.1) * 0.074,
                0.035,
                1.66,
            )
            dust = (
                self._haze(self.pencil_layer, 8.0 * self.px_scale) * 0.115
                + self._haze(self.pencil_layer, 22.0 * self.px_scale) * 0.15
            ) * self.pencil.dust_scale
            raw_p = self.pencil_layer * tooth + dust * np.clip(
                1.0 + self._field(4.0) * 0.55 + grain * 0.44, 0.055, 2.4
            )
            if float(self.eraser_layer.max()) > 1e-4:
                er_w = 0.055 if opt.is_dim_photo else 0.032
                raw_p += (
                    self.eraser_layer * er_w
                    + self._haze(self.eraser_layer, 7.0 * self.px_scale) * 0.09
                    + self._haze(self.eraser_layer, 19.0 * self.px_scale) * 0.20
                ) * np.clip(0.86 + self._field(23.0) * 0.52 + grain2 * 0.38, 0.0, 1.78)

            # Automatically adapt graphite contrast slightly in dim light
            max_a = self.pencil.max_alpha * (0.94 if opt.is_dim_photo else 1.0)
            p_alpha = max_a * (1.0 - np.exp(-raw_p * self.pencil.density_scale))
            sig1 = max(0.65, opt.psf_sigma * 0.85)
            sig2 = sig1 * 1.90
            w1 = 0.70 if opt.is_dim_photo else 0.78
            p_alpha = w1 * self._blur(p_alpha, sig1) + (1.0 - w1) * self._blur(p_alpha, sig2)
            p_alpha += p_alpha * grain * (0.030 if opt.is_dim_photo else 0.023)

            tint = np.float32(self.pencil.tint_rgb)
            out = out * (1.0 - p_alpha[:, :, None] * tint[None, None, :])
            p_noise_amp = float(np.clip(opt.luma_noise_std * 0.55, 1.8, 3.6))
            p_noise = self.rng.standard_normal((h, w), dtype=np.float32)
            if opt.noise_corr_sigma > 0.2:
                p_noise = self._blur(p_noise, opt.noise_corr_sigma * 0.7)
            out += p_noise[:, :, None] * p_alpha[:, :, None] * p_noise_amp

        # ---- 3. PHYSICAL BALLPOINT PEN LAYER (Paper-Coupled Beer-Lambert Paste + Camera MTF) ----
        if float(self.pen_layer.max()) > 1e-4:
            hf_scale = 0.056 if opt.is_dim_photo else 0.042
            hm_scale = 0.024 if opt.is_dim_photo else 0.017
            pen_fiber = np.clip(
                0.94 + high_fine * hf_scale + high_med * hm_scale + grain * 0.19 + grain2 * 0.15 + self._field(4.8) * 0.09,
                0.18,
                1.50,
            )
            raw_ink = self.pen_layer * pen_fiber + self._blur(
                self.pen_layer, 1.4 * self.px_scale
            ) * 0.085 * np.clip(1.0 + high_med * hm_scale + grain2 * 0.24, 0.3, 1.7)

            # Sum the deposited paste before absorption. Thin tracks transmit
            # paper colour, crossings approach a glossy, nearly opaque film.
            depth = np.log1p(raw_ink * self.pen.density_scale)
            ink_cov = 1.0 - np.exp(-depth)
            absorb = np.float32(self.pen.absorb_rgb)
            glare = np.float32(self.pen.glare_rgb) * self.pen.glare_amount
            gloss = glare * (ink_cov[:, :, None] ** 2)
            loss = (1 - np.exp(-depth[:, :, None] * absorb)) * (1 - gloss)
            # Multi-scale camera optical PSF matched to measured optics
            # The estimated PSF is already the effective spread. Compensate
            # for the nib prefilter and the wider halo kernels below.
            s_core = max(.59, opt.psf_sigma * .74)
            s_mid = s_core * 1.82
            s_tail = s_core * 3.10
            # Blur reflected light, not pigment concentration.
            core, mid = (.60, .29) if opt.is_dim_photo else (.66, .25)
            def camera(a):
                return (core * self._blur(a, s_core) + mid * self._blur(a, s_mid)
                        + (1 - core - mid) * self._blur(a, s_tail))

            ink_cov = camera(ink_cov)
            out *= 1 - camera(loss)

            # Inject matched luminance + RGB chroma sensor noise into ink pixels
            l_amp = float(np.clip(opt.luma_noise_std * 0.65, 2.2, 4.2))
            c_amp = np.float32([max(0.55, min(1.3, c * 1.15)) for c in opt.chroma_noise_std])
            luma_n = self.rng.standard_normal((h, w), dtype=np.float32)
            chroma_n = self.rng.standard_normal((h, w, 3), dtype=np.float32)
            if opt.noise_corr_sigma > 0.2:
                luma_n = self._blur(luma_n, opt.noise_corr_sigma * 0.85)
                chroma_n = self._blur(chroma_n, opt.noise_corr_sigma * 1.15)
            # Filtering correlates neighboring pixels but also lowers their RMS.
            luma_n /= max(1e-6, float(luma_n.std()))
            chroma_n /= max(1e-6, float(chroma_n.std()))
            out += (luma_n[:, :, None] * l_amp + chroma_n * c_amp[None, None, :]) * (ink_cov[:, :, None] ** 0.75)

        return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))

    def save(self, output_path: str | Path, quality: int = 92) -> Image.Image:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pic = self.composite()
        if out.suffix.lower() in (".jpg", ".jpeg"):
            pic.save(out, quality=quality, subsampling=0)
        else:
            pic.save(out, compress_level=3)
        return pic
