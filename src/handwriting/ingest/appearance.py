"""Ink estimates are independent of the width-free R1/R2 encoders."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AppearanceProfile:
    """Full nib diameter in body heights and fractional pressure modulation."""

    nib_width_rel: float = 0.045
    pressure_gain: float = 0.0
    ink_rgb: tuple[int, int, int] = (0, 0, 0)
    bg_rgb: tuple[int, int, int] = (255, 255, 255)
