# notebook-sketch-mcp

**100% procedural Python ballpoint-pen and graphite-pencil diagram renderer on real photographed notebook paper — with automatic grid/optics calibration, CLI, and MCP server.**

*Created by GPT-6.3 Astra and Gemini 4 Neon.*

> **Zero AI image generation.** Every circle, arrow, indentation groove, ink skip, paper-fiber highlight, and handwritten letter is synthesized mathematically with NumPy, SciPy, OpenCV, and Pillow directly onto any photographed notebook sheet.

---

## Visual Showcase

### 1. Bright Desk Photo — Dark Indigo Ballpoint Scheme + Slanted HB Graphite Text
Rendered with `notebook-sketch render` on [`examples/papers/grid_bright.jpg`](examples/papers/grid_bright.jpg) using [`examples/specs/tcp_lifecycle_fsm.json`](examples/specs/tcp_lifecycle_fsm.json) (`blue_ballpoint` + `slanted_hb`, `+2.4°` angle, `zero_overlap: true`):

![TCP Connection Lifecycle FSM rendered in ballpoint pen and graphite pencil on checkered notebook paper](docs/assets/example_tcp_fsm.jpg)

### 2. 100% Native Close-Up — Paper Groove, Oil-Paste Ink & Graphite Grain
Notice the directional paper indentation trough alongside the pen strokes, darker indigo oil-paste absorption coupled to real paper fibers, two-stroke hand-drawn arrowheads with pooled ink tips, natural off-track circle loop closure, and camera-matched lens softness & sensor grain:

![100% native close-up showing ballpoint pen indentation groove, dark ink pooling, and graphite pencil texture](docs/assets/example_closeup.png)

### 3. Dim Room Photo — Muted Navy Ballpoint + Upright 2H Graphite Text
Rendered on [`examples/papers/grid_dim.jpg`](examples/papers/grid_dim.jpg) using [`examples/specs/coffee_dispenser_fsm.json`](examples/specs/coffee_dispenser_fsm.json) (`navy_ballpoint` + `upright_2h`, `-2.6°` opposite tilt, dim low-light optics matching, `zero_overlap: true`):

![Smart Coffee Dispenser FSM rendered in muted navy ballpoint pen and upright 2H pencil on dim notebook paper](docs/assets/example_coffee_fsm.jpg)

### 4. All-Pencil IEC Combinational Logic Circuit — Bus Rails, Inversion Bubbles & Boolean Overbars
Rendered in pure graphite pencil (`geometry_medium="pencil"`, `text_medium="pencil"`, `upright_2h`) on [`examples/papers/grid_dim.jpg`](examples/papers/grid_dim.jpg) using [`examples/specs/iec_logic_circuit.json`](examples/specs/iec_logic_circuit.json) (`coordinate_mode: "grid"`, `F(ALARM) = xȳz̄w ∨ x̄yzw̄`, `+1.5°` tilt, `zero_overlap: true`):

![All-pencil IEC combinational logic circuit with NOT inversion bubbles, 8 grid-snapped vertical bus rails, junction dots, and Unicode Boolean overbars](docs/assets/example_logic_circuit.jpg)

---

## How the Physics & Calibration Pipeline Works

1. **Automatic Paper, Grid & Curvature Calibration (`calibration.py`):**
   - Loads any photographed sheet (`.heic`, `.jpg`, `.jpeg`, `.png`, `.webp`) with EXIF orientation handling.
   - Extracts a luminance + chroma grid response map and runs a **2D FFT** over the central page to automatically detect grid pitch (`cell_px_x`, `cell_px_y`), orientation angle, and signal-to-noise ratio.
   - Tracks grid lines strip-by-strip across the sheet, solves intersection coordinates, and fits a **RANSAC homography + smooth `RectBivariateSpline` curvature residual** so strokes bend naturally across curved notebook bindings.
   - Automatically falls back to a clean virtual grid on plain/unlined paper when no grid peaks are present.
   - Supports optional photographic variation (`crop`, `angle_deg`, `perspective_tilt`, `contrast`, `brightness`, `white_balance`, `lighting_grad`) while composing the exact camera homography so strokes rasterize once at native sensor resolution without double-resampling blur.

2. **Automatic Camera Optics & Lighting Estimation (`optics.py`):**
   - **Lighting vector:** fits a 2D illumination plane across low-pass paper luminance to align ballpoint groove embossing with the actual room light direction.
   - **Camera optical PSF (`psf_sigma`):** fits perpendicular Gaussian profiles across printed grid lines and deconvolves nominal line width to match lens softness.
   - **Sensor noise floor:** robustly estimates high-frequency luminance std, per-channel RGB chroma noise, and low-light ISP spatial denoising smoothness.

3. **Dual-Medium Procedural Rendering (`engine.py`, `glyphs.py`):**
   - **Ballpoint Pen:** presses a continuous `groove_layer` for subtle directional Sobel emboss relief; deposits 6 micro-striated ball-track filaments with railroading, touchdown wetting lag, curvature thinning, subtle micro-skips, and apex ink beads; composites via Beer-Lambert dye absorption coupled directly to the photo's real multi-scale paper-fiber luminance map, multi-scale camera PSF blur, and matched RGB sensor noise.
   - **Graphite Pencil:** deposits 10 staggered carbon grain trails modulated by real paper tooth fibers, subtle carbon dust haze, pressure variation, and optional faint background eraser smudges.
   - **Handwritten Bezier Stroke Font:** custom vector stroke font covering full English Latin (`A–Z`, `a–z`), Ukrainian/Cyrillic (`А–Я`, `а–я`, `Є/є`, `І/і`, `Ї/ї`, `Ґ/ґ`), digits (`0–9`), engineering/math symbols (`→`, `←`, `↔`, `¬`, `·`, `±`, `≤`, `≥`, `≠`, `№`, `&`, etc.), and **first-class Boolean overbars** via inline Unicode combining overlines (`\u0304`, `\u0305`, precomposed macrons like `ā`) or explicit `overbars` indices — with distinct `slanted_hb`, `upright_2h`, and `neat_technical` handwriting styles.
   - **Mix & Match Media:** set `geometry_medium` (`pen` or `pencil`) and `text_medium` (`pencil` or `pen`) independently.

4. **Collision-Aware Layout & Pixel-Level Overlap Verification (`renderer.py`):**
   - Automatically places state nodes and nudges transition labels outward away from nodes, shafts, crossing diagonals, and other labels.
   - Dilates the rendered geometry mask by a configurable grid-cell safety margin and reports exact `raw_touch_px`, `margin_overlap_px`, and `zero_overlap` metrics in every CLI and MCP response.

---

## Quickstart

### Installation

```bash
git clone https://github.com/killlilwinters/notebook-sketch-mcp.git
cd notebook-sketch-mcp
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### CLI Usage

**1. Inspect any blank notebook photo** (prints detected grid pitch, tilt, usable bounds, PSF sigma, noise floor, and lighting vector as JSON):

```bash
notebook-sketch inspect examples/papers/grid_bright.jpg
```

**2. Render a diagram spec onto a notebook photo:**

```bash
notebook-sketch render \
  --paper examples/papers/grid_bright.jpg \
  --spec examples/specs/tcp_lifecycle_fsm.json \
  --output out/tcp_fsm.jpg \
  --crop=0.06,0.13,0.85,0.68 \
  --angle=2.4 \
  --tilt=0.028,-0.020 \
  --contrast=1.10 \
  --geometry-medium pen \
  --text-medium pencil \
  --pen-color blue_ballpoint \
  --style slanted_hb \
  --seed 202611
```

**3. Print the full JSON schema, presets, and minimal example:**

```bash
notebook-sketch schema
```

**4. Start the MCP stdio server:**

```bash
notebook-sketch-mcp
# or:
notebook-sketch mcp
```

---

## Minimal Diagram Spec Example

```json
{
  "title": "Simple Finite State Machine",
  "coordinate_mode": "normalized",
  "nodes": [
    { "id": "idle", "label": "S0 (IDLE)", "sublabel": "Waiting", "x": 0.25, "y": 0.50 },
    { "id": "run",  "label": "S1 (RUN)",  "sublabel": "Active",  "x": 0.75, "y": 0.50 }
  ],
  "edges": [
    { "src": "idle", "dst": "run",  "label": "start & ready",  "bow": -0.9, "label_side": "above" },
    { "src": "run",  "dst": "idle", "label": "stop | timeout", "bow": -0.9, "label_side": "below" }
  ],
  "footer": "Outputs: Y_run = S1; Y_idle = ¬S1",
  "eraser_marks": true
}
```

In addition to state-transition graphs (`nodes` + `edges`), `DiagramSpec` supports rectangular/rounded boxes, IEC digital logic gates (`AND`, `OR`, `NOT`, `XOR`, `NAND`, `NOR`), and arbitrary freehand `primitives` (`line`, `arrow`, `polyline`, `rect`, `rounded_rect`, `circle`, `dot`, `text`, `eraser_smudge`).

---

## MCP Server Integration

For AI agents and MCP clients (Claude Desktop, Claude Code, Codex, Cursor, Antigravity, etc.), see the dedicated **[MCP Integration & Tool Reference (`MCP.md`)](MCP.md)**.

## Development & Tests

```bash
pytest -v
```

See [`AGENTS.md`](AGENTS.md) for architecture boundaries and contributor conventions.

## License

MIT — see [`LICENSE`](LICENSE).
