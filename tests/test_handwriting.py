"""Handwriting regression checks on an identity-calibrated sheet."""

import numpy as np
import pytest

from notebook_sketch.calibration import PaperCalibration
from notebook_sketch.engine import SketchEngine
from notebook_sketch.optics import estimate_optics


@pytest.fixture(scope="module")
def paper():
    image = np.full((220, 580, 3), 186, dtype=np.uint8)
    return PaperCalibration(
        image, 580, 220, "plain_paper", 10, 4, 56, 56, 56, 0, 0,
        (0, 10, 0, 4), estimate_optics(image, 56), lambda p: p * 56,
    )


@pytest.mark.parametrize("style", ["upright_2h", "slanted_hb"])
def test_adjacent_forms_have_distinct_stroke_paths(paper, style):
    engine = SketchEngine(paper, handwriting_style=style)
    for ch in ("abcdefghiklmnoprstuvwyACEMNOQRST0123456789"
               "абвгдеєиіклмнопрстучьяВГКМОПСТ"):
        paths = [engine._choose_form(ch)[1] for _ in range(7)]
        assert all(a != b for a, b in zip(paths, paths[1:])), ch


def test_motor_plan_varies_and_is_reproducible(paper):
    def write(seed):
        eng = SketchEngine(paper, seed=seed)
        # Use a single-form glyph to isolate motor variation from shape selection.
        for x in [1, 4]:
            eng.draw_text("X", x, 1.7, height=1)
        return eng.pen_layer

    ink = write(859)
    assert np.array_equal(ink, write(859))
    assert not np.array_equal(ink, write(860))
    assert ink[:, :168].any() and ink[:, 168:336].any()
    assert not np.array_equal(ink[:, :168], ink[:, 168:336])


def test_default_medium_channels_and_layout(paper):
    eng = SketchEngine(paper)
    eng.draw_circle(2, 2, 1.3)
    eng.draw_arrow((3.3, 2), (6, 2))
    assert eng.pencil_layer.any() and not eng.pen_layer.any()
    graphite = eng.pencil_layer.copy()
    text = "Coffee 00 · тт"
    measured = eng.measure_text(text)
    assert eng.draw_text(text, 4, 1.4) == measured
    assert eng.draw_text("x̄", 2, 2, fit=.6) == .6
    assert eng.groove_layer.any() and eng.pen_layer.any()
    assert np.array_equal(eng.pencil_layer, graphite)
    assert eng.check_overlap()["zero_overlap"]


def test_profiles_change_structure_proportion_and_frequency(paper):
    flowing, block, drafting = (
        SketchEngine(paper, handwriting_style=style, seed=361)
        for style in ("slanted_hb", "upright_2h", "neat_technical")
    )
    assert block.pen.name == "navy_ballpoint"
    assert flowing.pen.name == drafting.pen.name == "blue_ballpoint"
    assert block.pen.tip_radius > 1.25 * flowing.pen.tip_radius
    assert SketchEngine(paper, "red_ballpoint", "upright_2h").pen.name == "red_ballpoint"

    # Rotation or shear cannot change a path's stroke and control-point counts.
    def topology(engine, char):
        return tuple(tuple(map(len, path)) for path in engine.glyphs[char][1])

    for char in "тпвгQRM2oa":
        assert topology(flowing, char) != topology(block, char), char
    assert topology(drafting, "A") != topology(flowing, "A")
    sample = "Q2 (R2)  AB  01234"
    assert block.measure_text(sample) < .85 * flowing.measure_text(sample)
    assert drafting.measure_text(sample) > flowing.measure_text(sample)

    def frequency(engine, char, target):
        count = 0
        for _ in range(200):
            engine._choose_form(" ")
            count += engine._choose_form(char) == target
        return count / 200

    for char in "тпQR2":
        shape = flowing.glyphs[char]
        assert frequency(flowing, char, shape) > .7
        assert frequency(block, char, shape) < .25
