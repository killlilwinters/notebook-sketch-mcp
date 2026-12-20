# AGENTS.md

Contributor and coding-agent guide for `notebook-sketch-mcp`.

## Repository Layout

- `src/notebook_sketch/`
  - `presets.py` — Immutable physical dataclasses for ballpoint ink (`PEN_PRESETS`), graphite grades (`PENCIL_PRESETS`), and handwriting styles (`HANDWRITING_PRESETS`).
  - `optics.py` — Automatic photographic & optical estimation (`estimate_optics`): paper luminance, directional lighting gradient vector, robust MAD sensor noise floor, ISP denoising smoothness, and grid-line Gaussian PSF sigma.
  - `calibration.py` — Automatic notebook grid detection (`2D FFT` pitch/orientation + strip line tracking + RANSAC homography + `RectBivariateSpline` curvature warp), plain-paper fallback, EXIF-aware image loading (`.heic`/`.jpg`/`.png`/`.webp`), and photographic framing/angle/tone transforms.
  - `glyphs.py` — Procedural cubic/quadratic Bezier stroke font (English Latin, Ukrainian/Cyrillic, digits, math/engineering symbols) with `slanted` and `upright` variants.
  - `engine.py` — `SketchEngine`: physical ballpoint pen (`groove_layer` directional emboss, 6-filament railroading, micro-skips, pooling, Beer-Lambert paper-fiber-coupled compositing, camera-matched PSF & RGB noise) and graphite pencil (10-trail tooth-modulated carbon grain & haze), plus semantic geometry/text overlap checks.
  - `spec.py` — Pydantic v2 `DiagramSpec` schema (`NodeSpec`, `EdgeSpec`, `LogicGateSpec`, `PrimitiveSpec`).
  - `renderer.py` — High-level layout, crossing-edge detection, collision-aware label nudging, and `render_diagram()` orchestration.
  - `cli.py` — `notebook-sketch` CLI (`inspect`, `render`, `schema`, `mcp`).
  - `mcp_server.py` — Stdio MCP server (`notebook-sketch-mcp`) compatible with both `mcp` 2.x (`MCPServer`) and 1.x (`FastMCP`).
- `examples/papers/` — EXIF-stripped blank notebook paper templates (`grid_bright.jpg`, `grid_dim.jpg`).
- `examples/specs/` — Pure English reference JSON specs.
- `docs/assets/` — Rendered showcase images and 100% close-up crop referenced by `README.md`.
- `tests/` — `pytest` suite covering calibration/optics, CLI/renderer end-to-end, and MCP server tool discovery/execution.

## Running Tests & Commands

```bash
# Run full test suite
.venv/bin/pytest -v

# CLI smoke check
.venv/bin/notebook-sketch inspect examples/papers/grid_bright.jpg
.venv/bin/notebook-sketch schema
```

## Coding & Physics Conventions

- **Zero AI image generation:** all rendering must remain 100% deterministic, procedural Python given a `seed`.
- **No hardcoded photo coordinates:** grid detection, lighting vectors, PSF blur, and noise floors must be computed automatically from the input photo.
- **No double-resampling blur:** compose camera transforms (`M_cam`) with grid warps so pen/pencil strokes rasterize once in final canvas pixel space.
- **Privacy & hygiene:** never commit personal names, coursework files, local machine paths, or images containing EXIF/GPS metadata.
