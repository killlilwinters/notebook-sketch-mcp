"""Declarative Pydantic v2 schema for notebook diagrams, graphs, logic gates, and primitives."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class NodeSpec(BaseModel):
    """A state-graph or flowchart node."""

    id: str = Field(..., description="Unique node identifier referenced by edges.")
    label: str = Field(..., description="Primary handwritten label inside the node.")
    sublabel: str | None = Field(None, description="Optional second line of text centered below label.")
    shape: Literal["circle", "rect", "rounded_rect"] = Field("circle", description="Node outline shape.")
    x: float | None = Field(None, description="X coordinate (0..1 in normalized mode, or grid cells in grid mode). Auto-laid out if omitted.")
    y: float | None = Field(None, description="Y coordinate (0..1 in normalized mode, or grid cells in grid mode). Auto-laid out if omitted.")
    radius: float | None = Field(None, description="Circle radius in grid cells (default ~2.75).")
    width: float | None = Field(None, description="Rectangle width in grid cells (default ~5.2).")
    height: float | None = Field(None, description="Rectangle height in grid cells (default ~3.2).")


class EdgeSpec(BaseModel):
    """A directed or undirected transition arrow between two nodes."""

    src: str = Field(..., description="Source node id.")
    dst: str = Field(..., description="Destination node id.")
    label: str | None = Field(None, description="Optional transition label (use '\\n' for two lines).")
    directed: bool = Field(True, description="Draw hand-drawn two-stroke arrowhead at destination.")
    bow: float = Field(0.0, description="Optional lateral curve bow in grid cells (0 = nearly straight).")
    label_along: float | None = Field(None, description="Fractional position 0..1 along shaft (default 0.5).")
    label_offset: float | None = Field(None, description="Perpendicular offset from shaft in grid cells.")
    label_side: Literal["auto", "left", "right", "above", "below"] = Field(
        "auto", description="Preferred side of shaft for label placement."
    )
    label_rotate: bool | Literal["auto"] = Field(
        "auto", description="Rotate label parallel to diagonal shaft (true/false/'auto')."
    )
    label_x: float | None = Field(None, description="Explicit label X (overrides auto placement).")
    label_y: float | None = Field(None, description="Explicit label Y (overrides auto placement).")
    label_height: float | None = Field(None, description="Override label text height in grid cells.")
    label_fit: float | None = Field(None, description="Optional max width in grid cells for label text.")


class LogicGateSpec(BaseModel):
    """An IEC/GOST rectangular digital logic gate symbol."""

    type: Literal["AND", "OR", "NOT", "XOR", "NAND", "NOR"] = Field(..., description="Logic gate type.")
    x: float = Field(..., description="Center X coordinate.")
    y: float = Field(..., description="Center Y coordinate.")
    width: float = Field(2.4, description="Gate width in grid cells.")
    height: float = Field(3.2, description="Gate height in grid cells.")


class PrimitiveSpec(BaseModel):
    """Freehand geometric or text primitive for custom schematics and annotations."""

    kind: Literal["line", "arrow", "polyline", "rect", "rounded_rect", "circle", "dot", "text", "eraser_smudge"]
    points: list[tuple[float, float]] | None = Field(None, description="List of (x, y) points for line/arrow/polyline/eraser_smudge.")
    x: float | None = Field(None, description="Center or anchor X coordinate.")
    y: float | None = Field(None, description="Center or anchor Y coordinate.")
    width: float | None = Field(None, description="Width in grid cells (rect/rounded_rect).")
    height: float | None = Field(None, description="Height in grid cells (rect/rounded_rect or text height).")
    radius: float | None = Field(None, description="Radius in grid cells (circle/dot).")
    text: str | None = Field(None, description="Text content (kind='text').")
    align: Literal["left", "center", "right"] = Field("left", description="Text alignment.")
    angle_deg: float = Field(0.0, description="Text rotation angle in degrees.")
    fit: float | None = Field(None, description="Optional max text width in grid cells.")
    overbars: list[int] | None = Field(
        None,
        description="Optional 0-based character indices to draw Boolean negation bars above (merged with inline Unicode \\u0304/\\u0305 combining overlines).",
    )
    medium: Literal["auto", "pen", "pencil"] = Field("auto", description="Override medium for this primitive.")


class DiagramSpec(BaseModel):
    """Top-level declarative specification for a hand-drawn notebook diagram."""

    title: str | None = Field(None, description="Optional handwritten header above the diagram.")
    footer: str | list[str] | None = Field(None, description="Optional bottom equation/note line(s).")
    coordinate_mode: Literal["normalized", "grid"] = Field(
        "normalized",
        description="'normalized' maps x,y in [0,1] onto the calibrated usable grid area; 'grid' uses direct grid cell coordinates.",
    )
    nodes: list[NodeSpec] = Field(default_factory=list, description="State/flowchart nodes.")
    edges: list[EdgeSpec] = Field(default_factory=list, description="Transitions/arrows between nodes.")
    logic_gates: list[LogicGateSpec] = Field(default_factory=list, description="Optional IEC logic gate blocks.")
    primitives: list[PrimitiveSpec] = Field(default_factory=list, description="Optional freehand lines, arrows, shapes, and text.")
    eraser_marks: bool = Field(True, description="Add subtle faint erased-pencil marks in open background whitespace.")


def minimal_example_spec() -> dict:
    """Return a clean minimal working DiagramSpec example for agents and CLI users."""
    return {
        "title": "Simple Finite State Machine",
        "coordinate_mode": "normalized",
        "nodes": [
            {"id": "idle", "label": "S0 (IDLE)", "sublabel": "Waiting", "x": 0.25, "y": 0.50},
            {"id": "run", "label": "S1 (RUN)", "sublabel": "Active", "x": 0.75, "y": 0.50},
        ],
        "edges": [
            {"src": "idle", "dst": "run", "label": "start & ready", "bow": -0.9, "label_side": "above"},
            {"src": "run", "dst": "idle", "label": "stop | timeout", "bow": -0.9, "label_side": "below"},
        ],
        "footer": "Outputs: Y_run = S1; Y_idle = ¬S1",
        "eraser_marks": True,
    }
