"""Tests for Unicode combining overbars, explicit PrimitiveSpec overbars, and all-pencil IEC logic circuits."""

import json
from pathlib import Path

from notebook_sketch.calibration import calibrate_paper
from notebook_sketch.cli import main as cli_main
from notebook_sketch.engine import SketchEngine, parse_overbars
from notebook_sketch.renderer import render_diagram

REPO_ROOT = Path(__file__).resolve().parents[1]
DIM_PAPER = REPO_ROOT / "examples/papers/grid_dim.jpg"
BRIGHT_PAPER = REPO_ROOT / "examples/papers/grid_bright.jpg"
LOGIC_SPEC = REPO_ROOT / "examples/specs/iec_logic_circuit.json"


def test_parse_overbars_unicode_and_cyrillic_safety():
    clean, bars = parse_overbars("x\u0304y\u0305z")
    assert clean == "xyz"
    assert bars == {0, 1}

    # Precomposed macrons (e.g. ā, ō) decompose cleanly to base + overbar
    clean2, bars2 = parse_overbars("ābō")
    assert clean2 == "abo"
    assert bars2 == {0, 2}

    # Cyrillic й and ї use breve/diaeresis and MUST remain intact without spurious overbars
    clean3, bars3 = parse_overbars("їй")
    assert clean3 == "їй"
    assert bars3 == set()

    # Merge inline + explicit indices
    clean4, bars4 = parse_overbars("x\u0304yz", extra_overbars=(2,))
    assert clean4 == "xyz"
    assert bars4 == {0, 2}


def test_measure_text_ignores_combining_overlines():
    cal = calibrate_paper(BRIGHT_PAPER)
    eng = SketchEngine(cal)
    assert abs(eng.measure_text("x\u0304y\u0305z\u0304w") - eng.measure_text("xyzw")) < 1e-6
    assert abs(eng.measure_text("āb") - eng.measure_text("ab")) < 1e-6


def test_primitive_explicit_overbars_render(tmp_path: Path):
    out = tmp_path / "explicit_overbars.png"
    spec = {
        "coordinate_mode": "grid",
        "logic_gates": [{"type": "NOT", "x": 4.0, "y": 3.0, "width": 1.6, "height": 1.4}],
        "primitives": [
            {"kind": "text", "text": "xyzw", "x": 7.0, "y": 3.2, "height": 0.72, "overbars": [1, 3]},
        ],
        "eraser_marks": False,
    }
    res = render_diagram(
        BRIGHT_PAPER,
        out,
        spec,
        geometry_medium="pencil",
        text_medium="pencil",
        handwriting_style="upright_2h",
        seed=12,
    )
    assert out.exists()
    assert res.overlap["zero_overlap"] is True


def test_cli_render_iec_logic_circuit_all_pencil_zero_overlap(tmp_path: Path, capsys):
    out = tmp_path / "logic_out.jpg"
    rc = cli_main([
        "render",
        "--paper", str(DIM_PAPER),
        "--spec", str(LOGIC_SPEC),
        "--output", str(out),
        "--crop=0.03,0.12,0.94,0.68",
        "--angle=1.5",
        "--tilt=0.020,-0.015",
        "--contrast=1.14",
        "--brightness=0.09",
        "--white-balance=1.01,1.01,0.99",
        "--lighting-grad=-0.04,0.03",
        "--geometry-medium", "pencil",
        "--text-medium", "pencil",
        "--style", "upright_2h",
        "--seed", "202633",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert out.exists()
    assert payload["geometry_medium"] == "pencil"
    assert payload["text_medium"] == "pencil"
    assert payload["overlap"]["zero_overlap"] is True
    assert payload["overlap"]["raw_touch_px"] == 0
