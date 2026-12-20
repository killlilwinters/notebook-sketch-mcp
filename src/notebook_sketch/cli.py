"""Command-line interface for notebook-sketch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from notebook_sketch import __version__
from notebook_sketch.calibration import PhotoTransform, calibrate_paper
from notebook_sketch.presets import HANDWRITING_PRESETS, PEN_PRESETS, PENCIL_PRESETS
from notebook_sketch.renderer import render_diagram
from notebook_sketch.spec import DiagramSpec, minimal_example_spec


def _parse_floats(val: str | None, expected: int, name: str) -> tuple[float, ...] | None:
    if val is None:
        return None
    parts = [float(x.strip()) for x in val.split(",")]
    if len(parts) != expected:
        raise ValueError(f"--{name} expects {expected} comma-separated numbers, got {len(parts)}")
    return tuple(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="notebook-sketch",
        description="Procedural ballpoint-pen and graphite-pencil notebook diagram renderer.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_insp = sub.add_parser("inspect", help="Analyze a notebook photo (grid, angle, optics PSF, noise, lighting).")
    p_insp.add_argument("image", help="Path to blank notebook photo (.heic, .jpg, .png, .webp).")
    p_insp.add_argument("--crop", default=None, help="Optional crop 'x,y,w,h' (normalized 0..1 or pixels).")
    p_insp.add_argument("--angle", type=float, default=0.0, help="Optional rotation in degrees.")
    p_insp.add_argument("--tilt", default=None, help="Optional perspective keystone 'kx,ky' (e.g. '0.03,-0.02').")

    # render
    p_ren = sub.add_parser("render", help="Render a JSON diagram spec onto a photographed notebook sheet.")
    p_ren.add_argument("--paper", required=True, help="Path to blank notebook photo.")
    p_ren.add_argument("--spec", required=True, help="Path to DiagramSpec JSON file.")
    p_ren.add_argument("--output", required=True, help="Output image path (.png or .jpg).")
    p_ren.add_argument("--crop", default=None, help="Optional crop 'x,y,w,h' (normalized 0..1 or pixels).")
    p_ren.add_argument("--angle", type=float, default=0.0, help="Optional camera rotation in degrees.")
    p_ren.add_argument("--tilt", default=None, help="Optional perspective keystone 'kx,ky'.")
    p_ren.add_argument("--contrast", type=float, default=1.0, help="Contrast multiplier (default 1.0).")
    p_ren.add_argument("--brightness", type=float, default=0.0, help="Brightness offset (-0.3..0.3).")
    p_ren.add_argument("--white-balance", default=None, help="RGB gain 'r,g,b' (e.g. '1.03,1.01,0.96').")
    p_ren.add_argument("--lighting-grad", default=None, help="Directional lighting gradient 'gx,gy'.")
    p_ren.add_argument("--geometry-medium", choices=["pen", "pencil"], default="pencil")
    p_ren.add_argument("--text-medium", choices=["pen", "pencil"], default="pen")
    p_ren.add_argument("--pen-color", choices=list(PEN_PRESETS.keys()), help="Override the writing style’s ballpoint")
    p_ren.add_argument("--style", choices=list(HANDWRITING_PRESETS.keys()), default="slanted_hb")
    p_ren.add_argument("--pencil", choices=list(PENCIL_PRESETS.keys()), default=None)
    p_ren.add_argument("--seed", type=int, default=42)
    p_ren.add_argument("--no-auto-nudge", action="store_true", help="Disable collision-aware label nudging.")

    # schema
    sub.add_parser("schema", help="Print the full DiagramSpec JSON schema, presets, and minimal example.")

    # mcp
    sub.add_parser("mcp", help="Launch the Model Context Protocol (MCP) stdio server.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        tf = PhotoTransform(
            crop=_parse_floats(args.crop, 4, "crop"),
            angle_deg=args.angle,
            perspective_tilt=_parse_floats(args.tilt, 2, "tilt") or (0.0, 0.0),
        )
        cal = calibrate_paper(args.image, transform=tf)
        print(json.dumps(cal.to_summary_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "render":
        spec_data = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        tf = PhotoTransform(
            crop=_parse_floats(args.crop, 4, "crop"),
            angle_deg=args.angle,
            perspective_tilt=_parse_floats(args.tilt, 2, "tilt") or (0.0, 0.0),
            contrast=args.contrast,
            brightness=args.brightness,
            white_balance=_parse_floats(args.white_balance, 3, "white-balance") or (1.0, 1.0, 1.0),
            lighting_grad=_parse_floats(args.lighting_grad, 2, "lighting-grad") or (0.0, 0.0),
        )
        res = render_diagram(
            paper_path=args.paper,
            output_path=args.output,
            spec=spec_data,
            transform=tf,
            geometry_medium=args.geometry_medium,
            text_medium=args.text_medium,
            pen_preset=args.pen_color,
            handwriting_style=args.style,
            pencil_preset=args.pencil,
            seed=args.seed,
            auto_nudge=not args.no_auto_nudge,
        )
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "schema":
        payload = {
            "schema": DiagramSpec.model_json_schema(),
            "presets": {
                "pen_colors": {k: v.description for k, v in PEN_PRESETS.items()},
                "pencil_grades": {k: v.description for k, v in PENCIL_PRESETS.items()},
                "handwriting_styles": {k: v.description for k, v in HANDWRITING_PRESETS.items()},
            },
            "example": minimal_example_spec(),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "mcp":
        from notebook_sketch.mcp_server import main as run_mcp

        run_mcp()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
