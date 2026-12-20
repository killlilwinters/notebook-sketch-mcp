"""High-level diagram layout, collision-aware label placement, and rendering orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from notebook_sketch.calibration import PaperCalibration, PhotoTransform, calibrate_paper
from notebook_sketch.engine import SketchEngine
from notebook_sketch.spec import DiagramSpec, EdgeSpec, NodeSpec


@dataclass
class RenderResult:
    output_path: str
    width_px: int
    height_px: int
    calibration: dict
    overlap: dict
    geometry_medium: str
    text_medium: str
    pen_preset: str
    handwriting_style: str
    seed: int

    def to_dict(self) -> dict:
        return {
            "output_path": self.output_path,
            "width_px": self.width_px,
            "height_px": self.height_px,
            "geometry_medium": self.geometry_medium,
            "text_medium": self.text_medium,
            "pen_preset": self.pen_preset,
            "handwriting_style": self.handwriting_style,
            "seed": self.seed,
            "overlap": self.overlap,
            "calibration": self.calibration,
        }


def _point_to_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def _auto_node_positions(nodes: list[NodeSpec], box: tuple[float, float, float, float]) -> dict[str, np.ndarray]:
    """Assign clean default grid positions for any node missing x or y."""
    x0, x1, y0, y1 = box
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    rx, ry = (x1 - x0) * 0.36, (y1 - y0) * 0.34
    n = len(nodes)
    out: dict[str, np.ndarray] = {}
    for i, nd in enumerate(nodes):
        if n == 1:
            ax, ay = cx, cy
        elif n == 2:
            ax, ay = x0 + (x1 - x0) * (0.28 if i == 0 else 0.72), cy
        elif n == 4:
            # Classic 2x2 clockwise starting top-left
            coords = [(0.28, 0.25), (0.72, 0.25), (0.72, 0.75), (0.28, 0.75)]
            fx, fy = coords[i]
            ax, ay = x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy
        else:
            ang = -np.pi + 2.0 * np.pi * i / n
            ax = cx + rx * np.cos(ang)
            ay = cy + ry * np.sin(ang)
        out[nd.id] = np.array([ax, ay], dtype=np.float64)
    return out


def _segments_cross(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> bool:
    def ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])
    # Ignore shared endpoints
    if (
        np.linalg.norm(a0 - b0) < 0.2
        or np.linalg.norm(a0 - b1) < 0.2
        or np.linalg.norm(a1 - b0) < 0.2
        or np.linalg.norm(a1 - b1) < 0.2
    ):
        return False
    return (ccw(a0, b0, b1) != ccw(a1, b0, b1)) and (ccw(a0, a1, b0) != ccw(a0, a1, b1))


def _score_label_box(
    center: np.ndarray,
    box_w: float,
    box_h: float,
    angle_deg: float,
    node_obstacles: list[tuple[np.ndarray, float]],
    edge_segments: list[tuple[np.ndarray, np.ndarray]],
    placed_boxes: list[tuple[float, float, float, float]],
    canvas_bounds: tuple[float, float, float, float],
) -> float:
    """Compute minimum clearance of a rotated label box against nodes, edges, other labels, and canvas borders."""
    rad = np.deg2rad(angle_deg)
    ca, sa = np.cos(rad), np.sin(rad)
    # Sample 9 points across the label bounding box
    pts = []
    for fx in (-0.48, 0.0, 0.48):
        for fy in (-0.85, -0.40, 0.08):
            lx = fx * box_w
            ly = fy * box_h
            pts.append(center + np.array([lx * ca - ly * sa, lx * sa + ly * ca]))
    pts_arr = np.array(pts)

    bx0, by0 = float(pts_arr[:, 0].min()), float(pts_arr[:, 1].min())
    bx1, by1 = float(pts_arr[:, 0].max()), float(pts_arr[:, 1].max())
    gx0, gx1, gy0, gy1 = canvas_bounds
    border_clear = min(bx0 - gx0, gx1 - bx1, by0 - gy0, gy1 - by1)

    min_d = border_clear
    for p in pts_arr:
        for nc, nr in node_obstacles:
            d = float(np.linalg.norm(p - nc)) - nr
            if d < min_d:
                min_d = d
        for s0, s1 in edge_segments:
            d = _point_to_seg_dist(p, s0, s1)
            if d < min_d:
                min_d = d
    # Check clearance against previously placed text bounding boxes
    for ox0, oy0, ox1, oy1 in placed_boxes:
        dx = max(ox0 - bx1, bx0 - ox1, 0.0)
        dy = max(oy0 - by1, by0 - oy1, 0.0)
        if dx == 0.0 and dy == 0.0:
            # Overlapping text box -> heavy penalty
            d = -2.0
        else:
            d = float(np.hypot(dx, dy))
        if d < min_d:
            min_d = d
    return min_d


def render_diagram(
    paper_path: str | Path,
    output_path: str | Path,
    spec: DiagramSpec | dict,
    *,
    transform: PhotoTransform | None = None,
    geometry_medium: Literal["pen", "pencil"] = "pencil",
    text_medium: Literal["pen", "pencil"] = "pen",
    pen_preset: str = "blue_ballpoint",
    handwriting_style: str = "slanted_hb",
    pencil_preset: str | None = None,
    seed: int = 42,
    auto_nudge: bool = True,
    jpeg_quality: int = 92,
) -> RenderResult:
    """Calibrate a notebook photo, lay out and render a DiagramSpec, verify overlap, and save output."""
    if isinstance(spec, dict):
        spec = DiagramSpec.model_validate(spec)

    cal: PaperCalibration = calibrate_paper(paper_path, transform=transform)
    eng = SketchEngine(
        calibration=cal,
        pen_preset=pen_preset,
        handwriting_style=handwriting_style,
        pencil_preset=pencil_preset,
        seed=seed,
    )

    gx0, gx1, gy0, gy1 = cal.usable_bounds
    uw = gx1 - gx0
    uh = gy1 - gy0

    # Reserve vertical bands for title and footer in normalized mode
    has_title = bool(spec.title)
    footer_lines = (
        [spec.footer] if isinstance(spec.footer, str) else (list(spec.footer) if spec.footer else [])
    )
    top_pad = 1.45 if has_title else 0.35
    bot_pad = (0.95 * len(footer_lines) + 0.55) if footer_lines else 0.35
    diag_box = (gx0 + 0.35, gx1 - 0.35, gy0 + top_pad, gy1 - bot_pad)

    grid_ox = float(np.ceil(gx0))
    grid_oy = float(np.ceil(gy0))

    def map_xy(x: float, y: float) -> np.ndarray:
        if spec.coordinate_mode == "grid":
            return np.array([grid_ox + x, grid_oy + y], dtype=np.float64)
        bx0, bx1, by0, by1 = diag_box
        return np.array([bx0 + x * (bx1 - bx0), by0 + y * (by1 - by0)], dtype=np.float64)

    # 1. Title
    if spec.title:
        title_h = min(0.76, max(0.56, uh * 0.042))
        max_tw = uw * 0.94
        est_w = eng.measure_text(spec.title, height=title_h)
        eng.draw_text(
            spec.title,
            x=0.5 * (gx0 + gx1),
            y=gy0 + title_h + 0.12,
            height=title_h,
            fit=max_tw if est_w > max_tw else None,
            align="center",
            medium=text_medium,
        )

    # 2. Nodes (geometry + inside labels)
    auto_pos = _auto_node_positions(spec.nodes, diag_box)
    node_centers: dict[str, np.ndarray] = {}
    node_bounds: dict[str, object] = {}
    node_obstacles: list[tuple[np.ndarray, float]] = []
    default_r = min(2.82, max(2.15, min(uw, uh) * 0.145))

    for nd in spec.nodes:
        if nd.x is not None and nd.y is not None:
            c = map_xy(nd.x, nd.y)
        else:
            c = auto_pos[nd.id]
        node_centers[nd.id] = c

        if nd.shape == "circle":
            r = nd.radius if nd.radius is not None else default_r
            node_bounds[nd.id] = eng.draw_circle(c[0], c[1], r, medium=geometry_medium)
            node_obstacles.append((c, r))
            inner_w = r * 1.48
        else:
            rw = nd.width if nd.width is not None else default_r * 2.05
            rh = nd.height if nd.height is not None else default_r * 1.25
            node_bounds[nd.id] = eng.draw_rect(
                c[0], c[1], rw, rh, medium=geometry_medium, rounded=(nd.shape == "rounded_rect")
            )
            node_obstacles.append((c, 0.55 * max(rw, rh)))
            inner_w = rw * 0.80

        # Centered text inside node with comfortable margin from border
        l1_h = min(0.68, default_r * 0.25)
        l2_h = min(0.54, default_r * 0.20)
        if nd.sublabel:
            w1 = eng.measure_text(nd.label, height=l1_h)
            w2 = eng.measure_text(nd.sublabel, height=l2_h)
            eng.draw_text(
                nd.label,
                c[0],
                c[1] - 0.16,
                height=l1_h,
                fit=inner_w if w1 > inner_w else None,
                align="center",
                medium=text_medium,
            )
            eng.draw_text(
                nd.sublabel,
                c[0],
                c[1] + 0.78,
                height=l2_h,
                fit=inner_w if w2 > inner_w else None,
                align="center",
                medium=text_medium,
            )
        else:
            w1 = eng.measure_text(nd.label, height=l1_h)
            eng.draw_text(
                nd.label,
                c[0],
                c[1] + l1_h * 0.36,
                height=l1_h,
                fit=inner_w if w1 > inner_w else None,
                align="center",
                medium=text_medium,
            )

    # 3. Edges (arrows first, collecting exact rendered segments for zero-overlap label placement)
    edge_records: list[tuple[EdgeSpec, np.ndarray, np.ndarray, np.ndarray]] = []
    all_edge_segs: list[tuple[np.ndarray, np.ndarray]] = []
    for ed in spec.edges:
        c0 = node_centers[ed.src]
        c1 = node_centers[ed.dst]
        v = c1 - c0
        dist = float(np.linalg.norm(v))
        # Shift attachment angle slightly when bowed so curved edges leave/enter gracefully
        bow_ang = np.arctan2(ed.bow * 1.4, max(dist, 1.0)) if abs(ed.bow) > 1e-4 else 0.0
        ang_out = float(np.arctan2(v[1], v[0])) + bow_ang
        ang_in = float(np.arctan2(-v[1], -v[0])) - bow_ang
        p0 = node_bounds[ed.src](ang_out)
        p1 = node_bounds[ed.dst](ang_in)
        pts = eng.draw_arrow(p0, p1, medium=geometry_medium, directed=ed.directed, bow=ed.bow)
        edge_records.append((ed, p0, p1, pts))
        # Sample shaft into ~4 chord segments for fast accurate clearance checks
        idxs = np.linspace(0, len(pts) - 1, 5).astype(int)
        for k in range(len(idxs) - 1):
            all_edge_segs.append((pts[idxs[k]], pts[idxs[k + 1]]))

    # Detect crossing edge pairs (so diagonal labels avoid the X-intersection!)
    crossing_edges: set[int] = set()
    for i in range(len(edge_records)):
        _, a0, a1, _ = edge_records[i]
        for j in range(i + 1, len(edge_records)):
            _, b0, b1, _ = edge_records[j]
            if _segments_cross(a0, a1, b0, b1):
                crossing_edges.add(i)
                crossing_edges.add(j)

    # 4. Edge labels with collision-aware placement
    diagram_center = (
        np.mean(list(node_centers.values()), axis=0)
        if node_centers
        else np.array([0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)])
    )
    canvas_safe = (gx0 + 0.15, gx1 - 0.15, gy0 + (top_pad if has_title else 0.2), gy1 - (bot_pad if footer_lines else 0.2))
    placed_boxes: list[tuple[float, float, float, float]] = []

    for idx, (ed, p0, p1, pts) in enumerate(edge_records):
        if not ed.label:
            continue
        lines = ed.label.split("\n")
        lh = ed.label_height if ed.label_height is not None else (0.52 if idx in crossing_edges else 0.60)
        max_line_w = max(eng.measure_text(ln, height=lh) for ln in lines)
        box_w = min(ed.label_fit, max_line_w) if ed.label_fit else max_line_w
        box_h = lh * (1.0 + 1.25 * (len(lines) - 1))

        if ed.label_x is not None and ed.label_y is not None:
            anchor = map_xy(ed.label_x, ed.label_y)
            rot = 0.0
            if ed.label_rotate is True:
                vec = p1 - p0
                rot = float(np.rad2deg(np.arctan2(vec[1], vec[0])))
                if rot > 90.0:
                    rot -= 180.0
                elif rot < -90.0:
                    rot += 180.0
            for li, ln in enumerate(lines):
                y_off = li * (lh * 1.25)
                rad = np.deg2rad(rot)
                pos = anchor + np.array([-y_off * np.sin(rad), y_off * np.cos(rad)])
                eng.draw_text(
                    ln,
                    pos[0],
                    pos[1],
                    height=lh,
                    fit=ed.label_fit if eng.measure_text(ln, height=lh) > (ed.label_fit or 1e9) else None,
                    align="center",
                    angle_deg=rot,
                    medium=text_medium,
                )
            continue

        # Automatic placement along shaft
        vec = p1 - p0
        raw_ang = float(np.rad2deg(np.arctan2(vec[1], vec[0])))
        # Readable left-to-right angle in [-90, 90]
        read_ang = raw_ang
        if read_ang > 90.0:
            read_ang -= 180.0
        elif read_ang < -90.0:
            read_ang += 180.0

        is_nearly_horiz = abs(read_ang) < 16.0
        is_nearly_vert = abs(read_ang) > 74.0
        if ed.label_rotate is True:
            rot = read_ang
        elif ed.label_rotate is False:
            rot = 0.0
        else:
            # 'auto': rotate parallel on crossing diagonals, horizontal elsewhere for easy reading
            rot = read_ang if (idx in crossing_edges and not is_nearly_horiz and not is_nearly_vert) else 0.0

        t_default = ed.label_along if ed.label_along is not None else (0.72 if idx in crossing_edges else 0.50)
        off_default = ed.label_offset if ed.label_offset is not None else 0.78

        # Build candidate (anchor, align, rot, preference_bonus) configurations
        candidates: list[tuple[np.ndarray, str, float, float]] = []
        t_list = [t_default]
        if auto_nudge and ed.label_along is None:
            t_list.extend([0.66, 0.34] if idx in crossing_edges else [0.50, 0.58, 0.42])

        for t_val in t_list:
            pi = int(np.clip(round(t_val * (len(pts) - 1)), 2, len(pts) - 3))
            base_pt = pts[pi]
            tang = pts[min(len(pts) - 1, pi + 2)] - pts[max(0, pi - 2)]
            tang /= max(1e-6, float(np.linalg.norm(tang)))
            n_left = np.array([-tang[1], tang[0]])
            # Ensure n_out points away from diagram center
            out_sign = 1.0 if float(np.dot(base_pt - diagram_center, n_left)) >= 0 else -1.0

            if ed.label_side == "above":
                dirs = [(np.array([0.0, -1.0]), 0.2)]
            elif ed.label_side == "below":
                dirs = [(np.array([0.0, 1.0]), 0.2)]
            elif ed.label_side == "left":
                dirs = [(np.array([-1.0, 0.0]), 0.2)]
            elif ed.label_side == "right":
                dirs = [(np.array([1.0, 0.0]), 0.2)]
            else:
                # Strongly prefer placing labels on the outward side of ring/polygon graphs
                dirs = [(out_sign * n_left, 0.45), (-out_sign * n_left, 0.0)]

            off_mults = [1.0, 1.35, 1.75] if auto_nudge else [1.0]
            for dvec, side_bonus in dirs:
                for om in off_mults:
                    dist_off = off_default * om
                    if is_nearly_vert and rot == 0.0:
                        if dvec[0] >= 0:
                            anchor = base_pt + np.array([dist_off * 0.75 + 0.5 * box_w, 0.25 * lh])
                        else:
                            anchor = base_pt + np.array([-(dist_off * 0.75 + 0.5 * box_w), 0.25 * lh])
                    elif rot == 0.0:
                        # Shift diagonally along outward normal + account for horizontal text width
                        anchor = base_pt + np.array([
                            dvec[0] * (dist_off + 0.32 * box_w),
                            dvec[1] * (dist_off + (0.65 * lh if dvec[1] > 0 else 0.18 * lh)),
                        ])
                    else:
                        extra = 0.45 * lh if dvec[1] > 0 else 0.15 * lh
                        anchor = base_pt + dvec * (dist_off + extra)
                    # Mild penalty for pushing too far from the shaft so it stays clearly associated
                    dist_pen = -0.18 * (om - 1.0)
                    candidates.append((anchor, "center", rot, side_bonus + dist_pen))

        best_anchor, best_align, best_rot, _ = candidates[0]
        if auto_nudge and len(candidates) > 1:
            best_score = -1e9
            for cand_anchor, cand_align, cand_rot, bonus in candidates:
                clear = _score_label_box(
                    cand_anchor, box_w, box_h, cand_rot, node_obstacles, all_edge_segs, placed_boxes, canvas_safe
                )
                # Cap clearance reward past 0.85 cells so nearby outward placement wins over far-away placement
                sc = min(clear, 0.85) + (bonus if clear > 0.22 else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_anchor, best_align, best_rot = cand_anchor, cand_align, cand_rot

        # Record placed label box to prevent subsequent labels colliding with it
        rad_b = np.deg2rad(best_rot)
        ca_b, sa_b = np.cos(rad_b), np.sin(rad_b)
        bpts = [
            best_anchor + np.array([fx * box_w * ca_b - fy * box_h * sa_b, fx * box_w * sa_b + fy * box_h * ca_b])
            for fx in (-0.5, 0.5)
            for fy in (-0.9, 0.1)
        ]
        bpts_arr = np.array(bpts)
        placed_boxes.append((
            float(bpts_arr[:, 0].min()),
            float(bpts_arr[:, 1].min()),
            float(bpts_arr[:, 0].max()),
            float(bpts_arr[:, 1].max()),
        ))

        rad = np.deg2rad(best_rot)
        line_step = lh * 1.24
        for li, ln in enumerate(lines):
            # Shift multi-line block so its vertical center matches best_anchor
            dy_line = (li - (len(lines) - 1) * 0.5) * line_step
            pos = best_anchor + np.array([-dy_line * np.sin(rad), dy_line * np.cos(rad)])
            eng.draw_text(
                ln,
                pos[0],
                pos[1],
                height=lh,
                fit=ed.label_fit if eng.measure_text(ln, height=lh) > (ed.label_fit or 1e9) else None,
                align=best_align,
                angle_deg=best_rot,
                medium=text_medium,
            )

    # 5. Logic gates
    for lg in spec.logic_gates:
        c = map_xy(lg.x, lg.y)
        eng.draw_logic_gate(
            c[0], c[1], lg.width, lg.height, lg.type, geom_medium=geometry_medium, text_medium=text_medium
        )

    # 6. Freehand primitives
    for pr in spec.primitives:
        med = geometry_medium if pr.medium == "auto" else pr.medium
        t_med = text_medium if pr.medium == "auto" else pr.medium
        if pr.kind == "line" and pr.points and len(pr.points) >= 2:
            p0, p1 = map_xy(*pr.points[0]), map_xy(*pr.points[1])
            eng.draw_line(p0, p1, medium=med)
        elif pr.kind == "arrow" and pr.points and len(pr.points) >= 2:
            p0, p1 = map_xy(*pr.points[0]), map_xy(*pr.points[1])
            eng.draw_arrow(p0, p1, medium=med, directed=True)
        elif pr.kind == "polyline" and pr.points and len(pr.points) >= 2:
            mapped = [map_xy(px, py) for px, py in pr.points]
            for a, b in zip(mapped, mapped[1:]):
                eng.draw_line(a, b, medium=med)
        elif pr.kind in ("rect", "rounded_rect") and pr.x is not None and pr.y is not None:
            c = map_xy(pr.x, pr.y)
            eng.draw_rect(
                c[0], c[1], pr.width or 3.0, pr.height or 2.0, medium=med, rounded=(pr.kind == "rounded_rect")
            )
        elif pr.kind == "circle" and pr.x is not None and pr.y is not None:
            c = map_xy(pr.x, pr.y)
            eng.draw_circle(c[0], c[1], pr.radius or 2.0, medium=med)
        elif pr.kind == "dot" and pr.x is not None and pr.y is not None:
            c = map_xy(pr.x, pr.y)
            eng.draw_dot(c[0], c[1], medium=med, radius=pr.radius or 0.12)
        elif pr.kind == "text" and pr.text and pr.x is not None and pr.y is not None:
            c = map_xy(pr.x, pr.y)
            eng.draw_text(
                pr.text,
                c[0],
                c[1],
                height=pr.height or 0.65,
                fit=pr.fit,
                align=pr.align,
                angle_deg=pr.angle_deg,
                medium=t_med,
                overbars=tuple(pr.overbars) if pr.overbars else (),
            )
        elif pr.kind == "eraser_smudge" and pr.points and len(pr.points) >= 2:
            eng.add_eraser_smudge(map_xy(*pr.points[0]), map_xy(*pr.points[1]))

    # 7. Footer equations / notes
    if footer_lines:
        fh = min(0.60, max(0.48, uh * 0.032))
        max_fw = uw * 0.94
        y_start = gy1 - 0.28 - (len(footer_lines) - 1) * (fh * 1.48)
        for fi, fline in enumerate(footer_lines):
            fw = eng.measure_text(fline, height=fh)
            eng.draw_text(
                fline,
                x=0.5 * (gx0 + gx1),
                y=y_start + fi * (fh * 1.48),
                height=fh,
                fit=max_fw if fw > max_fw else None,
                align="center",
                medium=text_medium,
            )

    # 8. Optional subtle background eraser smudge in guaranteed clear whitespace
    if spec.eraser_marks:
        smudge_p = np.array([gx0 + uw * 0.86, gy0 + uh * 0.14])
        if all(np.linalg.norm(smudge_p - nc) > nr + 1.2 for nc, nr in node_obstacles):
            eng.add_eraser_smudge(smudge_p, smudge_p + np.array([1.4, -0.04]))

    overlap = eng.check_overlap(margin_cells=0.12)
    pic = eng.save(output_path, quality=jpeg_quality)

    return RenderResult(
        output_path=str(Path(output_path).resolve()),
        width_px=pic.size[0],
        height_px=pic.size[1],
        calibration=cal.to_summary_dict(),
        overlap=overlap,
        geometry_medium=geometry_medium,
        text_medium=text_medium,
        pen_preset=pen_preset,
        handwriting_style=handwriting_style,
        seed=seed,
    )
