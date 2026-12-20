"""Physical ink, graphite, and handwriting presets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PenPreset:
    name: str
    description: str
    absorb_rgb: tuple[float, float, float]
    density_scale: float
    glare_rgb: tuple[float, float, float]
    glare_amount: float
    tip_radius: float
    groove_dark: float
    groove_light: float
    groove_ao: float


@dataclass(frozen=True)
class PencilPreset:
    name: str
    description: str
    max_alpha: float
    density_scale: float
    lead_radius: float
    tint_rgb: tuple[float, float, float]
    dust_scale: float


@dataclass(frozen=True)
class HandwritingPreset:
    name: str
    description: str
    glyph_variant: str
    slant_range: tuple[float, float]
    spacing: float
    pencil_preset: str
    baseline_wave: float
    jitter_scale: float
    stroke_force: float
    preferred_form: float = 0.70
    join_probability: float = 0.0


PEN_PRESETS: dict[str, PenPreset] = {
    "blue_ballpoint": PenPreset(
        name="blue_ballpoint",
        description="Classic dark indigo-blue oil-paste ballpoint pen (Methyl Violet + Victoria Blue).",
        absorb_rgb=(3.05, 2.57, 1.04),
        density_scale=0.72,
        glare_rgb=(0.65, 0.72, 0.95),
        glare_amount=0.055,
        tip_radius=1.72,
        groove_dark=0.044,
        groove_light=0.032,
        groove_ao=0.016,
    ),
    "navy_ballpoint": PenPreset(
        name="navy_ballpoint",
        description="Deep muted navy-indigo ballpoint pen suited for dim ambient lighting.",
        absorb_rgb=(2.85, 2.35, 1.18),
        density_scale=0.68,
        glare_rgb=(0.75, 0.80, 0.95),
        glare_amount=0.080,
        tip_radius=1.64,
        groove_dark=0.038,
        groove_light=0.026,
        groove_ao=0.014,
    ),
    "black_ballpoint": PenPreset(
        name="black_ballpoint",
        description="Rich dark charcoal-black oil-paste ballpoint pen with slight warm-violet undertone.",
        absorb_rgb=(2.75, 2.72, 2.58),
        density_scale=0.74,
        glare_rgb=(0.82, 0.82, 0.86),
        glare_amount=0.065,
        tip_radius=1.68,
        groove_dark=0.042,
        groove_light=0.030,
        groove_ao=0.016,
    ),
    "red_ballpoint": PenPreset(
        name="red_ballpoint",
        description="Crimson-red correction ballpoint pen with realistic darkened oil-paste chroma.",
        absorb_rgb=(0.82, 2.75, 2.65),
        density_scale=0.72,
        glare_rgb=(0.95, 0.72, 0.70),
        glare_amount=0.060,
        tip_radius=1.66,
        groove_dark=0.040,
        groove_light=0.028,
        groove_ao=0.015,
    ),
}

PENCIL_PRESETS: dict[str, PencilPreset] = {
    "hb_graphite": PencilPreset(
        name="hb_graphite",
        description="Medium-dark HB graphite pencil with rich paper-tooth grain.",
        max_alpha=0.745,
        density_scale=1.15,
        lead_radius=2.85,
        tint_rgb=(0.994, 1.000, 1.008),
        dust_scale=1.0,
    ),
    "2h_graphite": PencilPreset(
        name="2h_graphite",
        description="Lighter, harder 2H drafting pencil with crisp light-gray tone.",
        max_alpha=0.595,
        density_scale=1.12,
        lead_radius=2.68,
        tint_rgb=(0.992, 1.000, 1.009),
        dust_scale=0.88,
    ),
    "2b_graphite": PencilPreset(
        name="2b_graphite",
        description="Soft dark 2B sketching pencil with broader lead and heavier carbon dust.",
        max_alpha=0.825,
        density_scale=1.22,
        lead_radius=3.15,
        tint_rgb=(0.996, 1.000, 1.006),
        dust_scale=1.25,
    ),
}

HANDWRITING_PRESETS: dict[str, HandwritingPreset] = {
    "slanted_hb": HandwritingPreset(
        name="slanted_hb",
        description="Right-slanted handwriting with occasional joins. Uses HB for pencil strokes.",
        glyph_variant="slanted",
        slant_range=(0.14, 0.225),
        spacing=0.132,
        pencil_preset="hb_graphite",
        baseline_wave=0.060,
        preferred_form=0.56,
        join_probability=0.26,
        jitter_scale=1.0,
        stroke_force=1.18,
    ),
    "upright_2h": HandwritingPreset(
        name="upright_2h",
        description="Compact upright printing with few joins. Uses 2H for pencil strokes.",
        glyph_variant="upright",
        slant_range=(-0.042, 0.025),
        spacing=0.126,
        pencil_preset="2h_graphite",
        baseline_wave=0.047,
        preferred_form=0.68,
        join_probability=0.06,
        jitter_scale=1.08,
        stroke_force=1.16,
    ),
    "neat_technical": HandwritingPreset(
        name="neat_technical",
        description="Tidy drafting-style technical lettering with mild forward slant and steady baseline.",
        glyph_variant="upright",
        slant_range=(0.025, 0.075),
        spacing=0.142,
        pencil_preset="hb_graphite",
        baseline_wave=0.010,
        jitter_scale=0.48,
        stroke_force=1.20,
    ),
}
