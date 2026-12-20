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
    pen_preset: str = "blue_ballpoint"
    aspect: float = 1.0
    lowercase_scale: float = 1.0
    gap_jitter: float = 0.2
    downstroke: float = 0.12
    circle_stretch: float = 1.0
    circle_roughness: float = 1.0
    sketch_pressure: float = 1.0
    arrow_scale: float = 1.0
    arrow_spread_deg: float = 0.0
    lettering_width: float = 1.0
    lift_taper: float = 0.0


PEN_PRESETS: dict[str, PenPreset] = {
    "blue_ballpoint": PenPreset(
        name="blue_ballpoint",
        description="Classic dark indigo-blue oil-paste ballpoint pen (Methyl Violet + Victoria Blue).",
        absorb_rgb=(3.05, 2.57, 1.04),
        density_scale=0.72,
        glare_rgb=(0.65, 0.72, 0.95),
        glare_amount=0.055,
        tip_radius=1.54,
        groove_dark=0.044,
        groove_light=0.032,
        groove_ao=0.016,
    ),
    "navy_ballpoint": PenPreset(
        name="navy_ballpoint",
        description="Deep muted navy-indigo ballpoint pen suited for dim ambient lighting.",
        absorb_rgb=(2.98, 2.53, 1.48),
        density_scale=0.77,
        glare_rgb=(0.75, 0.80, 0.95),
        glare_amount=0.080,
        tip_radius=2.09,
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
        slant_range=(0.213, 0.287),
        spacing=0.161,
        pencil_preset="hb_graphite",
        baseline_wave=0.077,
        preferred_form=0.81,
        join_probability=0.48,
        aspect=1.05,
        lowercase_scale=0.96,
        gap_jitter=0.29,
        circle_stretch=1.065,
        circle_roughness=0.80,
        arrow_scale=1.12,
        arrow_spread_deg=7.0,
        jitter_scale=1.0,
        stroke_force=1.18,
    ),
    "upright_2h": HandwritingPreset(
        name="upright_2h",
        description="Casual detached printing with curved stems and a light forward lean. Uses 2H for pencil strokes.",
        glyph_variant="upright",
        slant_range=(0.033, 0.083),
        spacing=0.152,
        pencil_preset="2h_graphite",
        baseline_wave=0.073,
        preferred_form=0.78,
        pen_preset="navy_ballpoint",
        aspect=0.995,
        lowercase_scale=0.935,
        gap_jitter=0.40,
        downstroke=0.245,
        lettering_width=0.755,
        lift_taper=0.62,
        circle_roughness=1.32,
        sketch_pressure=1.23,
        arrow_scale=0.84,
        arrow_spread_deg=-4.0,
        jitter_scale=1.08,
        stroke_force=1.12,
    ),
    "neat_technical": HandwritingPreset(
        name="neat_technical",
        description="Tidy drafting-style technical lettering with mild forward slant and steady baseline.",
        glyph_variant="technical",
        slant_range=(0.078, 0.097),
        aspect=1.10,
        gap_jitter=0.09,
        preferred_form=0.94,
        circle_roughness=0.43,
        spacing=0.142,
        pencil_preset="hb_graphite",
        baseline_wave=0.010,
        jitter_scale=0.29,
        stroke_force=1.20,
    ),
}
