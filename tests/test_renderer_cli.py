"""End-to-end tests for CLI inspect/render/schema and diagram rendering."""

import json
from pathlib import Path

from PIL import Image

from notebook_sketch.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIGHT_PAPER = REPO_ROOT / "examples/papers/grid_bright.jpg"
TCP_SPEC = REPO_ROOT / "examples/specs/tcp_lifecycle_fsm.json"
COFFEE_SPEC = REPO_ROOT / "examples/specs/coffee_dispenser_fsm.json"
DIM_PAPER = REPO_ROOT / "examples/papers/grid_dim.jpg"


def test_cli_inspect_outputs_valid_json(capsys):
    rc = cli_main(["inspect", str(BRIGHT_PAPER)])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["calibration_mode"] == "grid_detected"
    assert "optics" in data
    assert "usable_grid_bounds" in data


def test_cli_schema_outputs_schema_and_presets(capsys):
    rc = cli_main(["schema"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert "schema" in data
    assert "blue_ballpoint" in data["presets"]["pen_colors"]
    assert "slanted_hb" in data["presets"]["handwriting_styles"]
    assert len(data["example"]["nodes"]) == 2


def test_cli_render_tcp_fsm_zero_overlap(tmp_path: Path, capsys):
    out = tmp_path / "tcp_out.png"
    rc = cli_main([
        "render",
        "--paper", str(BRIGHT_PAPER),
        "--spec", str(TCP_SPEC),
        "--output", str(out),
        "--crop=0.06,0.13,0.85,0.68",
        "--angle=2.4",
        "--tilt=0.028,-0.020",
        "--contrast=1.10",
        "--pen-color", "blue_ballpoint",
        "--style", "slanted_hb",
        "--seed", "202611",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert out.exists()
    assert payload["geometry_medium"] == "pencil"
    assert payload["text_medium"] == "pen"
    assert payload["overlap"]["zero_overlap"] is True
    assert payload["overlap"]["raw_touch_px"] == 0
    with Image.open(out) as im:
        assert im.size == (payload["width_px"], payload["height_px"])


def test_cli_render_coffee_fsm_zero_overlap(tmp_path: Path, capsys):
    out = tmp_path / "coffee_out.jpg"
    rc = cli_main([
        "render",
        "--paper", str(DIM_PAPER),
        "--spec", str(COFFEE_SPEC),
        "--output", str(out),
        "--crop=0.06,0.11,0.88,0.70",
        "--angle=-2.6",
        "--tilt=-0.030,0.020",
        "--contrast=1.16",
        "--brightness=0.075",
        "--style", "upright_2h",
        "--seed", "202622",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert out.exists()
    assert payload["pen_preset"] == "navy_ballpoint"
    assert payload["geometry_medium"] == "pencil"
    assert payload["text_medium"] == "pen"
    assert payload["overlap"]["zero_overlap"] is True
    assert payload["overlap"]["raw_touch_px"] == 0
