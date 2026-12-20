# MCP Server Guide (`notebook-sketch-mcp`)

`notebook-sketch-mcp` exposes the procedural ballpoint-pen and graphite-pencil notebook rendering engine over the **Model Context Protocol (MCP)** using stdio transport. It enables AI agents to inspect blank notebook photos, construct valid diagram specs, render photorealistic hand-drawn diagrams with zero AI image generation, and programmatically verify zero overlap.

---

## Installation & Launch

Install the package in a Python 3.10+ virtual environment:

```bash
git clone https://github.com/killlilwinters/notebook-sketch-mcp.git
cd notebook-sketch-mcp
python3 -m venv .venv
.venv/bin/pip install -e .
```

Launch directly via stdio:

```bash
/path/to/notebook-sketch-mcp/.venv/bin/notebook-sketch-mcp
# Equivalent:
/path/to/notebook-sketch-mcp/.venv/bin/notebook-sketch mcp
```

Or with `uvx` once published/pointed to the repo:

```bash
uvx --from git+https://github.com/killlilwinters/notebook-sketch-mcp notebook-sketch-mcp
```

---

## Client Configuration Snippets

### Claude Desktop / Cursor / Antigravity (`mcpServers` JSON)

```json
{
  "mcpServers": {
    "notebook-sketch": {
      "command": "/path/to/notebook-sketch-mcp/.venv/bin/notebook-sketch-mcp",
      "args": []
    }
  }
}
```

### Using `uvx` directly from GitHub

```json
{
  "mcpServers": {
    "notebook-sketch": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/killlilwinters/notebook-sketch-mcp",
        "notebook-sketch-mcp"
      ]
    }
  }
}
```

### Claude Code CLI

```bash
claude mcp add notebook-sketch -- /path/to/notebook-sketch-mcp/.venv/bin/notebook-sketch-mcp
```

### Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.notebook-sketch]
command = "/path/to/notebook-sketch-mcp/.venv/bin/notebook-sketch-mcp"
args = []
```

---

## Available MCP Tools

### 1. `inspect_paper`
Calibrates a blank notebook photo without drawing anything. Returns detected grid dimensions, pixel cell spacing, page tilt angle, FFT grid confidence, usable grid bounds, and estimated camera optics (`psf_sigma`, `luma_noise_std`, `chroma_noise_std`, `lighting_vector`, `is_dim_photo`).

**Parameters:**
- `image_path` (`string`, required): Path to `.heic`, `.jpg`, `.jpeg`, `.png`, or `.webp` photo.
- `crop` (`list[float] | null`, optional): `[x, y, w, h]` in normalized `0..1` coordinates (when all values `<= 1.0`) or pixels.
- `angle_deg` (`float`, default `0.0`): Optional camera rotation in degrees.
- `perspective_tilt` (`list[float] | null`, optional): `[kx, ky]` subtle keystone tilt (e.g. `[0.03, -0.02]`).

**Returns:** JSON object with `width_px`, `height_px`, `calibration_mode` (`"grid_detected"` or `"plain_paper"`), `grid_cols`, `grid_rows`, `cell_px`, `detected_angle_deg`, `fft_snr`, `usable_grid_bounds`, and `optics`.

---

### 2. `render_diagram`
Renders a declarative `DiagramSpec` onto a photographed notebook sheet with physical ballpoint-pen and/or graphite-pencil simulation, saves the result, and returns pixel-exact overlap and calibration metrics.

#### Choosing media and handwriting

Omit both medium options for graphite geometry and ballpoint text, including gate symbols and equations. Set `text_medium="pencil"` for an all-graphite drawing. To reverse the defaults, pass `geometry_medium="pen"` and `text_medium="pencil"` together.

The handwriting style controls letter shapes with either medium. Use `slanted_hb` for more joins and a flowing baseline, `upright_2h` for soft curves, mostly detached letters and tapered pen strokes, or `neat_technical` for wide drafting letters with level crossbars. Common Latin and Ukrainian letters and digits have alternate stroke paths. Repeated letters use different forms when available. Each word also varies in slant, baseline, spacing and pen lifts. Keep `seed` fixed while comparing media.

Ballpoint strokes simulate a shallow groove aligned to the estimated light, a brief dip in ink flow after touchdown, thin upstrokes and pooling at tight turns. Ink builds up at crossings. The renderer uses the photographed paper texture and estimates lens softness and sensor noise from the sheet. These are visual approximations.

**Parameters:**
- `paper_path` (`string`, required): Path to blank notebook photo.
- `output_path` (`string`, required): Output file path (`.png` or `.jpg`).
- `spec` (`object`, required): `DiagramSpec` dictionary (see `get_spec_schema`).
- `crop` (`list[float] | null`, optional): `[x, y, w, h]` crop region (normalized `0..1` or pixels).
- `angle_deg` (`float`, default `0.0`): Slight camera rotation in degrees (e.g. `2.4` or `-2.8`) to differentiate multiple renders from the same base sheet.
- `perspective_tilt` (`list[float] | null`, optional): `[kx, ky]` mild keystone homography (e.g. `[0.028, -0.020]`).
- `contrast` (`float`, default `1.0`): Contrast multiplier around page midtone (e.g. `1.08` to `1.18`).
- `brightness` (`float`, default `0.0`): Additive normalized brightness offset (e.g. `-0.03` to `+0.08`).
- `white_balance` (`list[float] | null`, optional): `[r, g, b]` color gains (e.g. `[1.03, 1.01, 0.97]` warm or `[0.99, 1.01, 1.02]` cool).
- `lighting_grad` (`list[float] | null`, optional): `[gx, gy]` directional illumination gradient across the page.
- `geometry_medium` (`"pen" | "pencil"`, default `"pencil"`): Medium for circles, boxes, arrows, and logic gates.
- `text_medium` (`"pen" | "pencil"`, default `"pen"`): Medium for titles, labels, and footer equations.
- `pen_color` (`string | null`, optional) overrides the style. The default is `navy_ballpoint` for `upright_2h` and `blue_ballpoint` otherwise. Choose from `blue_ballpoint`, `navy_ballpoint`, `black_ballpoint`, `red_ballpoint`.
- `handwriting_style` (`string`, default `"slanted_hb"`): One of `slanted_hb`, `upright_2h`, `neat_technical`.
- `pencil_preset` (`string | null`, optional): Override graphite grade (`hb_graphite`, `2h_graphite`, `2b_graphite`).
- `seed` (`int`, default `42`): Deterministic seed for organic hand tremor, ink micro-skips, and jitter.
- `auto_nudge` (`bool`, default `true`): Automatically select non-overlapping label positions away from nodes, shafts, and other labels.

**Returns:**
```json
{
  "output_path": "/abs/path/to/output.jpg",
  "width_px": 2380,
  "height_px": 1428,
  "geometry_medium": "pencil",
  "text_medium": "pen",
  "pen_preset": "blue_ballpoint",
  "handwriting_style": "slanted_hb",
  "seed": 202611,
  "overlap": {
    "margin_cells": 0.12,
    "margin_px": 7,
    "raw_touch_px": 0,
    "margin_overlap_px": 0,
    "zero_overlap": true
  },
  "calibration": { "..." : "..." }
}
```

---

### 3. `list_presets`
Lists all supported ballpoint pen colors, graphite pencil grades, handwriting styles, and the full supported glyph character set (English Latin, Ukrainian/Cyrillic, digits, math/logic symbols).

---

### 4. `get_spec_schema`
Returns the exact Pydantic JSON schema for `DiagramSpec` along with a minimal working example payload so an agent can generate valid specs on the first call.

---

## Recommended Agent Workflow

1. **Discover schema & presets** (once per session): call `get_spec_schema()` and `list_presets()`.
2. **Inspect the target photo**: call `inspect_paper(image_path=...)` to check `calibration_mode`, `usable_grid_bounds`, and `optics.is_dim_photo`.
   - For dim photos (`is_dim_photo: true`), `navy_ballpoint` + `upright_2h` (or mild `+0.05..0.08` brightness lift) blends especially naturally.
   - When rendering multiple diagrams onto the same blank sheet, vary `angle_deg` (e.g. `+2.4` vs `-2.6`), `perspective_tilt`, `crop`, `contrast`, `white_balance`, and `seed` so each output looks like a freshly photographed sheet.
3. **Choose coordinate mode & media:**
   - Use `coordinate_mode: "normalized"` (`x, y` in `[0, 1]`) for state-transition graphs and flowcharts so the layout adapts automatically to any photo resolution or grid density.
   - Use `coordinate_mode: "grid"` for **IEC/GOST digital logic schematics** — `(0, 0)` snaps automatically to the top-left interior grid intersection of `usable_grid_bounds`, aligning vertical bus rails (`line`/`polyline`), solder junction `dot`s, and rectangular `logic_gates` (`NOT`, `AND`, `OR`, `XOR`, `NAND`, `NOR`) directly onto real photographed notebook grid lines.
   - For classic all-pencil engineering schematics, set both `geometry_medium: "pencil"` and `text_medium: "pencil"`.
4. **Boolean negation overbars:**
   - Any text field (`title`, `footer`, node/edge labels, or `primitives` with `kind: "text"`) automatically parses inline Unicode combining overlines (`\u0304` COMBINING MACRON, `\u0305` COMBINING OVERLINE, or precomposed macrons like `ā`) — e.g. `"xy\u0304z\u0304w"` renders as `xȳz̄w` with hand-drawn negation bars above `y` and `z`.
   - On `PrimitiveSpec(kind="text")`, you can also pass explicit 0-based character indices via `"overbars": [1, 2]` (merged with any inline combining marks).
   - See [`examples/specs/iec_logic_circuit.json`](examples/specs/iec_logic_circuit.json) for a complete 4-input all-pencil IEC logic circuit reference.
5. **Check `overlap.zero_overlap`**:
   - If `overlap.zero_overlap` is `true`, the diagram has strictly zero touching pixels and zero margin encroachments between geometry and text.
   - If `overlap.zero_overlap` is `false`, inspect the rendered image and adjust `radius`, `label_offset`, `label_along`, or `label_side` (or text baseline offsets in grid mode), then re-render until `zero_overlap` is `true`.
6. **Visually inspect the final PNG/JPEG** before presenting or embedding it in a document.
