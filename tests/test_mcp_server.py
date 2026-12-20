"""Tests for direct MCP server tool discovery and tool execution."""

import asyncio
import json
from pathlib import Path

from notebook_sketch.mcp_server import server

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIGHT_PAPER = REPO_ROOT / "examples/papers/grid_bright.jpg"


def _extract_json(call_result):
    # Support both mcp 2.x CallToolResult and mcp 1.x content tuples/lists
    content = getattr(call_result, "content", None)
    if content is None and isinstance(call_result, tuple):
        content = call_result[0]
    if isinstance(content, list) and content:
        first = content[0]
        text = getattr(first, "text", None)
        if text is not None:
            return json.loads(text)
    if isinstance(call_result, dict):
        return call_result
    raise AssertionError(f"Unexpected MCP call_tool result format: {type(call_result)} -> {call_result!r}")


def test_mcp_list_tools():
    tools = asyncio.run(server.list_tools())
    render = next(t for t in tools if t.name == "render_diagram")
    schema = getattr(render, "input_schema", None) or render.inputSchema
    defaults = schema["properties"]
    assert defaults["geometry_medium"]["default"] == "pencil"
    assert defaults["text_medium"]["default"] == "pen"
    names = {t.name for t in tools}
    assert {"inspect_paper", "render_diagram", "list_presets", "get_spec_schema"}.issubset(names)


def test_mcp_presets_and_schema():
    presets = _extract_json(asyncio.run(server.call_tool("list_presets", {})))
    assert "blue_ballpoint" in presets["pen_colors"]
    assert "upright_2h" in presets["handwriting_styles"]
    assert presets["supported_characters_count"] > 100

    schema = _extract_json(asyncio.run(server.call_tool("get_spec_schema", {})))
    assert "properties" in schema["schema"]
    assert "nodes" in schema["minimal_example"]


def test_mcp_inspect_and_render_roundtrip(tmp_path: Path):
    info = _extract_json(
        asyncio.run(server.call_tool("inspect_paper", {"image_path": str(BRIGHT_PAPER)}))
    )
    assert info["calibration_mode"] == "grid_detected"

    out_path = tmp_path / "mcp_diagram.png"
    spec = {
        "title": "MCP Logic & State Demo",
        "coordinate_mode": "normalized",
        "nodes": [
            {"id": "a", "label": "INIT", "sublabel": "Boot", "x": 0.26, "y": 0.45, "radius": 2.4},
            {"id": "b", "label": "READY", "sublabel": "Serve", "x": 0.74, "y": 0.45, "radius": 2.4},
        ],
        "edges": [
            {"src": "a", "dst": "b", "label": "ok · ¬err", "label_side": "above"},
        ],
        "logic_gates": [
            {"type": "AND", "x": 0.50, "y": 0.80, "width": 2.2, "height": 2.6},
        ],
        "footer": "Check: valid = ok · ¬err",
    }
    res = _extract_json(
        asyncio.run(
            server.call_tool(
                "render_diagram",
                {
                    "paper_path": str(BRIGHT_PAPER),
                    "output_path": str(out_path),
                    "spec": spec,
                    "crop": [0.08, 0.14, 0.84, 0.66],
                    "angle_deg": 1.8,
                    "geometry_medium": "pen",
                    "text_medium": "pencil",
                    "pen_color": "black_ballpoint",
                    "handwriting_style": "neat_technical",
                    "seed": 77,
                },
            )
        )
    )
    assert out_path.exists()
    assert res["overlap"]["zero_overlap"] is True
    assert res["pen_preset"] == "black_ballpoint"
