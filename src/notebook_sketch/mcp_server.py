"""Model Context Protocol (MCP) stdio server for notebook-sketch."""

from __future__ import annotations

from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer as _BaseMCPServer
except ImportError:  # mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as _BaseMCPServer  # type: ignore[no-redef]

from notebook_sketch import __version__
from notebook_sketch.calibration import PhotoTransform, calibrate_paper
from notebook_sketch.glyphs import supported_characters
from notebook_sketch.presets import HANDWRITING_PRESETS, PEN_PRESETS, PENCIL_PRESETS
from notebook_sketch.renderer import render_diagram as _render_diagram
from notebook_sketch.spec import DiagramSpec, minimal_example_spec

server = _BaseMCPServer(
    name="notebook-sketch-mcp",
    instructions=(
        "Procedural ballpoint-pen and graphite-pencil notebook diagram renderer. "
        "Workflow: call inspect_paper on a blank notebook photo to read usable grid bounds and optics, "
        "optionally call get_spec_schema or list_presets, then call render_diagram and check the "
        "returned overlap.zero_overlap metric."
    ),
)


@server.tool()
def inspect_paper(
    image_path: str,
    crop: list[float] | None = None,
    angle_deg: float = 0.0,
    perspective_tilt: list[float] | None = None,
) -> dict[str, Any]:
    """Calibrate a blank notebook photo: detects grid spacing, tilt, usable bounds, camera PSF blur, sensor noise, and lighting direction.

    Args:
        image_path: Path to a photographed notebook sheet (.heic, .jpg, .png, .webp).
        crop: Optional [x, y, w, h] crop region (normalized 0..1 or pixels).
        angle_deg: Optional camera rotation in degrees (e.g. -3.0 to +3.0).
        perspective_tilt: Optional [kx, ky] mild keystone tilt (e.g. [0.03, -0.02]).
    """
    tf = PhotoTransform(
        crop=tuple(crop) if crop and len(crop) == 4 else None,
        angle_deg=angle_deg,
        perspective_tilt=(perspective_tilt[0], perspective_tilt[1])
        if perspective_tilt and len(perspective_tilt) == 2
        else (0.0, 0.0),
    )
    cal = calibrate_paper(image_path, transform=tf)
    return cal.to_summary_dict()


@server.tool()
def render_diagram(
    paper_path: str,
    output_path: str,
    spec: dict[str, Any],
    crop: list[float] | None = None,
    angle_deg: float = 0.0,
    perspective_tilt: list[float] | None = None,
    contrast: float = 1.0,
    brightness: float = 0.0,
    white_balance: list[float] | None = None,
    lighting_grad: list[float] | None = None,
    geometry_medium: Literal["pen", "pencil"] = "pencil",
    text_medium: Literal["pen", "pencil"] = "pen",
    pen_color: str | None = None,
    handwriting_style: str = "slanted_hb",
    pencil_preset: str | None = None,
    seed: int = 42,
    auto_nudge: bool = True,
) -> dict[str, Any]:
    """Render a procedural ballpoint-pen and/or graphite-pencil diagram onto a photographed notebook sheet.

    Args:
        paper_path: Path to the blank notebook photo (.heic, .jpg, .png, .webp).
        output_path: Destination image path (.png or .jpg).
        spec: DiagramSpec dictionary with title, nodes, edges, logic_gates, primitives, and footer.
        crop: Optional [x, y, w, h] crop (normalized 0..1 or pixel coordinates).
        angle_deg: Optional slight camera rotation in degrees (e.g. +2.5 or -3.0).
        perspective_tilt: Optional [kx, ky] subtle keystone perspective shift (e.g. [0.03, -0.02]).
        contrast: Contrast multiplier around page midtone (default 1.0, e.g. 1.12).
        brightness: Brightness offset (default 0.0, e.g. -0.03 to +0.06).
        white_balance: Optional [r, g, b] tint gains (e.g. [1.03, 1.01, 0.96]).
        lighting_grad: Optional [gx, gy] gentle directional illumination falloff.
        geometry_medium: Medium for circles, boxes, arrows, and logic gates ('pen' or 'pencil').
        text_medium: Medium for title, labels, and footer equations ('pencil' or 'pen').
        pen_color: Optional override for the handwriting style’s ink ('blue_ballpoint', 'navy_ballpoint', 'black_ballpoint', 'red_ballpoint').
        handwriting_style: Handwriting preset ('slanted_hb', 'upright_2h', 'neat_technical').
        pencil_preset: Optional override for graphite grade ('hb_graphite', '2h_graphite', '2b_graphite').
        seed: Random seed controlling organic hand wobble, ink flow, and micro-skips.
        auto_nudge: Automatically choose edge-label offsets that maximize clearance from lines and nodes.
    """
    tf = PhotoTransform(
        crop=tuple(crop) if crop and len(crop) == 4 else None,
        angle_deg=angle_deg,
        perspective_tilt=(perspective_tilt[0], perspective_tilt[1])
        if perspective_tilt and len(perspective_tilt) == 2
        else (0.0, 0.0),
        contrast=contrast,
        brightness=brightness,
        white_balance=(white_balance[0], white_balance[1], white_balance[2])
        if white_balance and len(white_balance) == 3
        else (1.0, 1.0, 1.0),
        lighting_grad=(lighting_grad[0], lighting_grad[1])
        if lighting_grad and len(lighting_grad) == 2
        else (0.0, 0.0),
    )
    res = _render_diagram(
        paper_path=paper_path,
        output_path=output_path,
        spec=spec,
        transform=tf,
        geometry_medium=geometry_medium,
        text_medium=text_medium,
        pen_preset=pen_color,
        handwriting_style=handwriting_style,
        pencil_preset=pencil_preset,
        seed=seed,
        auto_nudge=auto_nudge,
    )
    return res.to_dict()


@server.tool()
def list_presets() -> dict[str, Any]:
    """List available ballpoint pen colors, graphite pencil grades, handwriting styles, and supported glyph set."""
    return {
        "version": __version__,
        "pen_colors": {k: v.description for k, v in PEN_PRESETS.items()},
        "pencil_grades": {k: v.description for k, v in PENCIL_PRESETS.items()},
        "handwriting_styles": {
            k: {
                "description": v.description,
                "glyph_variant": v.glyph_variant,
                "default_pencil": v.pencil_preset,
            }
            for k, v in HANDWRITING_PRESETS.items()
        },
        "supported_characters_count": len(supported_characters()),
        "supported_characters": supported_characters(),
    }


@server.tool()
def get_spec_schema() -> dict[str, Any]:
    """Return the exact DiagramSpec JSON schema and a minimal working example for constructing valid diagrams."""
    return {
        "schema": DiagramSpec.model_json_schema(),
        "minimal_example": minimal_example_spec(),
    }


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
