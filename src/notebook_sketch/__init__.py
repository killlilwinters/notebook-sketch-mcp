"""Procedural ballpoint-pen and graphite-pencil notebook diagram renderer."""

__version__ = "0.1.0"

from notebook_sketch.calibration import PaperCalibration, PhotoTransform, calibrate_paper
from notebook_sketch.optics import PaperOptics, estimate_optics
from notebook_sketch.presets import HANDWRITING_PRESETS, PEN_PRESETS, PENCIL_PRESETS
from notebook_sketch.renderer import RenderResult, render_diagram
from notebook_sketch.spec import DiagramSpec

__all__ = [
    "__version__",
    "DiagramSpec",
    "HANDWRITING_PRESETS",
    "PEN_PRESETS",
    "PENCIL_PRESETS",
    "PaperCalibration",
    "PaperOptics",
    "PhotoTransform",
    "RenderResult",
    "calibrate_paper",
    "estimate_optics",
    "render_diagram",
]
