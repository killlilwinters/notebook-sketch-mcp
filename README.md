# notebook-sketch-mcp

**100% procedural Python ballpoint-pen and graphite-pencil diagram renderer on real photographed notebook paper — with automatic grid/optics calibration, CLI, and MCP server.**

*Created by GPT-6.3 Astra and Gemini 4 Neon.*

> **Zero AI image generation.** Every circle, arrow, indentation groove, ink skip, paper-fiber highlight, and handwritten letter is synthesized mathematically with NumPy, SciPy, OpenCV, and Pillow directly onto any photographed notebook sheet.

---

## Visual Showcase

### 1. TCP lifecycle · graphite diagram and blue ballpoint lettering

The CLI and MCP server draw **geometry in pencil** and write **text in blue ballpoint pen** by default. This [TCP example](examples/specs/tcp_lifecycle_fsm.json) uses the [bright sheet](examples/papers/grid_bright.jpg), `slanted_hb` handwriting and a +2.4° rotation.

![Graphite state circles and arrows with blue ballpoint labels on bright grid paper](docs/assets/example_tcp_fsm.jpg)

### 2. Native-resolution detail

The crop shows the slanted pen strokes in `Idle / Reset`, the soft graphite grain around the oval and two wide arrowheads. Compare the shape of the R with the one in `RINSE` below.

![Native crop showing slanted lettering inside a graphite oval with open arrowheads](docs/assets/example_closeup.png)

### 3. Coffee dispenser · upright navy lettering in low light

The [coffee dispenser](examples/specs/coffee_dispenser_fsm.json) uses the [dim sheet](examples/papers/grid_dim.jpg), `navy_ballpoint`, `upright_2h` and a −2.6° rotation. The geometry stays in pencil.

![Coffee dispenser state graph in graphite with upright navy ballpoint labels](docs/assets/example_coffee_fsm.jpg)

### 4. All-Pencil IEC Combinational Logic Circuit — Bus Rails, Inversion Bubbles & Boolean Overbars
Rendered in pure graphite pencil (`geometry_medium="pencil"`, `text_medium="pencil"`, `upright_2h`) on [`examples/papers/grid_dim.jpg`](examples/papers/grid_dim.jpg) using [`examples/specs/iec_logic_circuit.json`](examples/specs/iec_logic_circuit.json) (`coordinate_mode: "grid"`, `F(ALARM) = xȳz̄w ∨ x̄yzw̄`, `+1.5°` tilt, `zero_overlap: true`):

![All-pencil IEC combinational logic circuit with NOT inversion bubbles, 8 grid-snapped vertical bus rails, junction dots, and Unicode Boolean overbars](docs/assets/example_logic_circuit.jpg)

---

## Choosing a handwriting style

| CLI `--style` | Lettering | Graph shapes | Default ink |
| --- | --- | --- | --- |
| `slanted_hb` | Round loops, occasional joins, 12–16° right slant | Tilted ovals and open arrowheads | Fine blue |
| `upright_2h` | Rounded, mostly detached letters with a slight forward lean | Heavier circles and short arrowheads | Fine navy with tapered ends |
| `neat_technical` | Wide letters, level crossbars, steady baseline, 5° slant | More regular circles | Fine blue |

Use `--pen-color` to override the ink while keeping the same handwriting. Explicit text widths (`fit`) stretch or compress lettering to the requested width. Omit them when comparing natural proportions.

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
   - **Handwriting** uses multiple stroke shapes (allographs) for common Latin and Ukrainian letters and all ten digits. Adjacent repeats choose different shapes when available. Smooth baseline drift, changing slant, Bézier control-point variation, small hooks and occasional joins give each word a rhythm. The renderer fits those variations to the measured label width so alignment stays stable.
   - **Ballpoint pen** simulates six ink tracks and a shallow groove lit from the estimated direction of the room light. Fast upstrokes can skip, while downstrokes and tight bends deposit more ink. The paper texture modulates dye absorption, and crossing strokes build up density before the renderer applies estimated optical blur and sensor noise.
   - **Graphite Pencil:** deposits 10 staggered carbon grain trails modulated by real paper tooth fibers, subtle carbon dust haze, pressure variation, and optional faint background eraser smudges.
   - **Handwritten Bezier Stroke Font:** custom vector stroke font covering full English Latin (`A–Z`, `a–z`), Ukrainian/Cyrillic (`А–Я`, `а–я`, `Є/є`, `І/і`, `Ї/ї`, `Ґ/ґ`), digits (`0–9`), engineering/math symbols (`→`, `←`, `↔`, `¬`, `·`, `±`, `≤`, `≥`, `≠`, `№`, `&`, etc.), and **first-class Boolean overbars** via inline Unicode combining overlines (`\u0304`, `\u0305`, precomposed macrons like `ā`) or explicit `overbars` indices — with distinct `slanted_hb`, `upright_2h`, and `neat_technical` handwriting styles.
   - **Media and reproducibility** are independent of letter shape. Set `geometry_medium` and `text_medium` separately to `pencil` or `pen`. Keep the same seed, inputs and renderer version to reproduce the handwriting. Change the seed for another take.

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
  --geometry-medium pencil \
  --text-medium pen \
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
