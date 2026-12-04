"""
Vice City — Peaceful & Heavenly Procedural Pixel-Art Animation (4 Times of Day)
===============================================================================
Vectorized NumPy shader + crisp dot-matrix Pygame renderer depicting a glowing
Miami / Vice City shoreline framed by pure-black foreground coconut palms across
four distinct, natural palettes:
  1. Morning  — peaceful peach-gold sunrise, fresh sky blue & shimmering teal sea
  2. Noon     — crystal azure sky, radiant sunbeams, turquoise sea & warm sand
  3. Evening  — glowing orange, pink, purple & blue Vice City sunset + neon lights
  4. Night    — starry midnight navy, moonbeams, white water sparkles & bright neon

Controls:
  1 / 2 / 3 / 4   Switch to Morning / Noon / Evening / Night
  C               Toggle smooth real-time cycle across all 4 times of day
  Space           Pause / resume animation
  G               Toggle dot-matrix pixel-cell grid overlay
  H               Toggle bottom telemetry bar
  S               Save current frame as PNG
  Q / Esc         Quit
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Logical pixel grid, loop timing & display scaling
# ---------------------------------------------------------------------------
W, H = 200, 150
CELL = 4
HUD_H = 24
HORIZON_Y = 75
LOOP_DUR = 4.0  # Exact seamless loop period in seconds for GIFs & motion

MODES = ("morning", "noon", "evening", "night")

NEON_CYAN = np.array([0.14, 0.94, 1.00], dtype=np.float32)
NEON_PINK = np.array([1.00, 0.22, 0.68], dtype=np.float32)
NEON_PURPLE = np.array([0.74, 0.30, 1.00], dtype=np.float32)
NEON_GOLD = np.array([1.00, 0.76, 0.24], dtype=np.float32)
NEON_ORANGE = np.array([1.00, 0.46, 0.14], dtype=np.float32)

FONT_3X5 = {
    "V": ["101", "101", "101", "101", "010"],
    "I": ["111", "010", "010", "010", "111"],
    "C": ["011", "100", "100", "100", "011"],
    "E": ["111", "100", "110", "100", "111"],
}


# ---------------------------------------------------------------------------
# Procedural shader primitives & fast 256-entry palette LUTs
# ---------------------------------------------------------------------------
def cell_hash(x, y, s=0):
    """Deterministic [0, 1) pseudo-random hash per integer grid cell."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    iz = np.floor(s).astype(np.int64) if np.ndim(s) else int(s)
    n = (ix * 374761393 + iy * 668265263 + iz * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF).astype(np.float32) / 16777216.0


def make_fbm_table(size: int = 64, octaves: int = 4, seed: int = 1) -> np.ndarray:
    """Precompute a tileable 2D fBm value-noise texture in [0, 1]."""
    out = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    total = 0.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for o in range(octaves):
        period = max(2, 3 << o)
        step = size / period
        gx = xx / step
        gy = yy / step
        x0 = np.floor(gx).astype(np.int32) % period
        y0 = np.floor(gy).astype(np.int32) % period
        x1 = (x0 + 1) % period
        y1 = (y0 + 1) % period
        fx = gx - np.floor(gx)
        fy = gy - np.floor(gy)
        sx = fx * fx * (3.0 - 2.0 * fx)
        sy = fy * fy * (3.0 - 2.0 * fy)
        c00 = cell_hash(x0, y0, seed + o * 17)
        c10 = cell_hash(x1, y0, seed + o * 17)
        c01 = cell_hash(x0, y1, seed + o * 17)
        c11 = cell_hash(x1, y1, seed + o * 17)
        val = (c00 * (1.0 - sx) + c10 * sx) * (1.0 - sy) + (
            c01 * (1.0 - sx) + c11 * sx
        ) * sy
        out += val * amp
        total += amp
        amp *= 0.5
    out /= total
    lo, hi = out.min(), out.max()
    return (out - lo) / max(1e-5, hi - lo)


def tex(table: np.ndarray, u, v) -> np.ndarray:
    """Bilinearly sample a tileable 2D procedural texture (power-of-2 size)."""
    mask = table.shape[0] - 1
    fu = np.floor(u)
    fv = np.floor(v)
    fx = u - fu
    fy = v - fv
    x0 = fu.astype(np.int32) & mask
    y0 = fv.astype(np.int32) & mask
    x1 = (x0 + 1) & mask
    y1 = (y0 + 1) & mask
    c00 = table[y0, x0]
    c10 = table[y0, x1]
    c01 = table[y1, x0]
    c11 = table[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (
        c01 * (1.0 - fx) + c11 * fx
    ) * fy


def build_lut(stops, size: int = 256) -> np.ndarray:
    """Bake multi-stop RGB ramp into a fast (256, 3) float32 lookup table."""
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)
    n = len(stops) - 1
    scaled = t * n
    idx = np.minimum(np.floor(scaled).astype(np.int32), n - 1)
    frac = (scaled - idx)[:, None]
    arr = np.asarray(stops, dtype=np.float32)
    return arr[idx] * (1.0 - frac) + arr[idx + 1] * frac


def ramp(v: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Fast LUT color ramp lookup for normalized float array `v`."""
    idx = np.clip((v * 255.0).astype(np.int32), 0, 255)
    return lut[idx]


def shiny_bloom(img: np.ndarray, threshold: float = 0.80, strength: float = 0.28) -> np.ndarray:
    """
    Targeted half-resolution bloom on ONLY the brightest shiny highlights
    (sun/moon core, neon tubes, pure white water glints) — keeps darks crisp
    with zero chalky/whitish wash.
    """
    bright = np.maximum(0.0, img - threshold)
    half = 0.25 * (bright[0::2, 0::2] + bright[0::2, 1::2] + bright[1::2, 0::2] + bright[1::2, 1::2])
    for _ in range(2):
        p = np.pad(half, ((0, 0), (1, 1), (0, 0)), mode="edge")
        half = 0.25 * p[:, :-2] + 0.50 * p[:, 1:-1] + 0.25 * p[:, 2:]
        p = np.pad(half, ((1, 1), (0, 0), (0, 0)), mode="edge")
        half = 0.25 * p[:-2, :] + 0.50 * p[1:-1, :] + 0.25 * p[2:, :]
    up = np.repeat(np.repeat(half, 2, axis=0), 2, axis=1)
    return np.clip(img + up * strength, 0.0, 1.0)


def wind(t: float, loop_dur: float = LOOP_DUR) -> float:
    """Smooth periodic ocean breeze harmonic over `loop_dur`."""
    w = 2.0 * math.pi * (t / loop_dur)
    return (
        0.58 * math.sin(w)
        + 0.28 * math.sin(2.0 * w + 0.9)
        + 0.14 * math.sin(3.0 * w + 2.1)
    )


def boardwalk_curve(x: np.ndarray | float) -> np.ndarray | float:
    """Ocean Drive promenade edge receding smoothly in perspective."""
    return 86.0 - 0.115 * x


def shore_curve(x: np.ndarray | float) -> np.ndarray | float:
    """Crescent Miami shoreline sweeping smoothly from Ocean Drive to foreground."""
    u = np.maximum(0.0, (x - 82.0) / 118.0)
    return 76.5 + 52.0 * (u**1.05) + 2.2 * np.sin(x * 0.05 + 0.3)


# ---------------------------------------------------------------------------
# 4 Natural Time-of-Day Themes (Morning, Noon, Evening w/ Orange, Night)
# ---------------------------------------------------------------------------
@dataclass
class TimeTheme:
    name: str
    sun_xy: tuple[float, float]
    sun_r: float
    is_moon: bool
    sky_lut: np.ndarray
    sun_core: np.ndarray
    sun_edge: np.ndarray
    sun_glow: np.ndarray
    ray_col: np.ndarray
    ray_strength: float
    cloud_dark: np.ndarray
    cloud_mid: np.ndarray
    cloud_lit: np.ndarray
    cloud_density: float
    star_alpha: float
    water_lut: np.ndarray
    water_sky_mix: float
    water_crest_col: np.ndarray
    water_shine_col: np.ndarray
    foam_outer: np.ndarray
    foam_inner: np.ndarray
    sand_lut: np.ndarray
    sand_trough_tint: np.ndarray
    mid_leaf_luts: list[np.ndarray]
    mid_trunk_lut: np.ndarray
    city_wall_mult: np.ndarray
    city_ambient_add: np.ndarray
    window_intensity: float
    neon_intensity: float
    beacon_intensity: float
    tiki_intensity: float
    mote_col: np.ndarray
    mote_alpha: float
    bloom_thresh: float
    bloom_strength: float


def build_themes() -> dict[str, TimeTheme]:
    """
    Build 4 rich, crystal-clear, peaceful themes:
      - morning: warm golden-peach sunrise + fresh sky blue + teal ocean
      - noon:    clear tropical azure + golden sunbeams + turquoise-blue sea
      - evening: fiery orange + hot pink + deep purple + blue Vice City dusk
      - night:   deep starry midnight indigo + silver moonbeams + electric neon
    """
    return {
        "morning": TimeTheme(
            name="morning",
            sun_xy=(136.0, 62.0),
            sun_r=11.0,
            is_moon=False,
            sky_lut=build_lut([
                (0.14, 0.34, 0.70),  # crisp morning sky blue
                (0.28, 0.48, 0.78),  # peaceful cerulean
                (0.68, 0.56, 0.74),  # warm rose-lilac dawn transition
                (0.98, 0.64, 0.48),  # warm golden-peach
                (1.00, 0.84, 0.58),  # radiant sunrise gold horizon
            ]),
            sun_core=np.array([1.00, 0.99, 0.92], dtype=np.float32),
            sun_edge=np.array([1.00, 0.74, 0.42], dtype=np.float32),
            sun_glow=np.array([0.46, 0.28, 0.14], dtype=np.float32),
            ray_col=np.array([1.00, 0.92, 0.76], dtype=np.float32),
            ray_strength=0.28,
            cloud_dark=np.array([0.30, 0.34, 0.58], dtype=np.float32),
            cloud_mid=np.array([0.74, 0.54, 0.64], dtype=np.float32),
            cloud_lit=np.array([1.00, 0.90, 0.78], dtype=np.float32),
            cloud_density=0.90,
            star_alpha=0.10,
            water_lut=build_lut([
                (0.06, 0.24, 0.54),  # deep morning teal-blue
                (0.09, 0.40, 0.68),  # luminous coastal cyan-blue
                (0.18, 0.54, 0.74),  # bright morning turquoise
                (0.76, 0.66, 0.68),  # rose-gold sunrise reflection
                (1.00, 0.96, 0.90),  # shiny white-gold sun glint
            ]),
            water_sky_mix=0.20,
            water_crest_col=np.array([0.24, 0.42, 0.50], dtype=np.float32),
            water_shine_col=np.array([1.00, 0.97, 0.90], dtype=np.float32),
            foam_outer=np.array([0.72, 0.92, 0.98], dtype=np.float32),
            foam_inner=np.array([1.00, 0.98, 0.96], dtype=np.float32),
            sand_lut=build_lut([
                (0.24, 0.28, 0.48),  # cool morning blue shadow
                (0.46, 0.38, 0.50),  # soft mauve-sand shadow
                (0.74, 0.52, 0.54),  # warm rose-gold sand
                (0.92, 0.70, 0.60),  # sunlit peach sand
                (1.00, 0.86, 0.74),  # warm golden shore highlight
            ]),
            sand_trough_tint=np.array([0.08, 0.16, 0.38], dtype=np.float32),
            mid_leaf_luts=[
                build_lut([(0.04, 0.10, 0.18), (0.08, 0.24, 0.26), (0.18, 0.42, 0.32), (0.46, 0.64, 0.40), (0.88, 0.88, 0.62)]),
                build_lut([(0.05, 0.10, 0.18), (0.14, 0.26, 0.28), (0.34, 0.46, 0.38), (0.76, 0.62, 0.50), (1.00, 0.88, 0.72)]),
                build_lut([(0.04, 0.12, 0.20), (0.10, 0.30, 0.36), (0.24, 0.52, 0.52), (0.56, 0.78, 0.70), (0.92, 0.96, 0.88)]),
            ],
            mid_trunk_lut=build_lut([(0.09, 0.07, 0.14), (0.22, 0.14, 0.20), (0.42, 0.26, 0.28), (0.68, 0.42, 0.38), (0.96, 0.70, 0.58)]),
            city_wall_mult=np.array([1.18, 1.12, 1.06], dtype=np.float32),
            city_ambient_add=np.array([0.10, 0.08, 0.10], dtype=np.float32),
            window_intensity=0.25,
            neon_intensity=0.45,
            beacon_intensity=0.35,
            tiki_intensity=0.0,
            mote_col=np.array([1.00, 0.96, 0.82], dtype=np.float32),
            mote_alpha=0.75,
            bloom_thresh=0.80,
            bloom_strength=0.28,
        ),
        "noon": TimeTheme(
            name="noon",
            sun_xy=(134.0, 22.0),
            sun_r=9.5,
            is_moon=False,
            sky_lut=build_lut([
                (0.06, 0.34, 0.82),  # rich tropical azure
                (0.14, 0.50, 0.92),  # clear ocean sky blue
                (0.28, 0.68, 0.96),  # luminous cerulean
                (0.52, 0.82, 0.98),  # bright sky cyan-blue
                (0.76, 0.92, 0.99),  # sunlit horizon air
            ]),
            sun_core=np.array([1.00, 1.00, 0.96], dtype=np.float32),
            sun_edge=np.array([1.00, 0.94, 0.74], dtype=np.float32),
            sun_glow=np.array([0.28, 0.26, 0.18], dtype=np.float32),
            ray_col=np.array([1.00, 0.98, 0.88], dtype=np.float32),
            ray_strength=0.30,
            cloud_dark=np.array([0.42, 0.56, 0.78], dtype=np.float32),
            cloud_mid=np.array([0.78, 0.86, 0.96], dtype=np.float32),
            cloud_lit=np.array([1.00, 1.00, 0.98], dtype=np.float32),
            cloud_density=0.85,
            star_alpha=0.0,
            water_lut=build_lut([
                (0.04, 0.28, 0.72),  # deep sapphire blue
                (0.06, 0.46, 0.84),  # crystal ocean blue
                (0.10, 0.66, 0.86),  # vibrant tropical turquoise
                (0.36, 0.84, 0.92),  # sunlit aqua shallow
                (0.96, 0.99, 1.00),  # shiny pure-white sunlight glints
            ]),
            water_sky_mix=0.18,
            water_crest_col=np.array([0.30, 0.58, 0.66], dtype=np.float32),
            water_shine_col=np.array([1.00, 1.00, 0.98], dtype=np.float32),
            foam_outer=np.array([0.66, 0.94, 1.00], dtype=np.float32),
            foam_inner=np.array([1.00, 1.00, 1.00], dtype=np.float32),
            sand_lut=build_lut([
                (0.24, 0.34, 0.56),  # crisp cool blue palm shadow
                (0.52, 0.48, 0.54),  # shaded warm sand
                (0.84, 0.74, 0.62),  # warm Miami golden beach sand
                (0.96, 0.86, 0.72),  # bright sunlit sand
                (1.00, 0.95, 0.84),  # shiny cream shell highlight
            ]),
            sand_trough_tint=np.array([0.06, 0.20, 0.48], dtype=np.float32),
            mid_leaf_luts=[
                build_lut([(0.03, 0.14, 0.14), (0.06, 0.32, 0.20), (0.14, 0.54, 0.26), (0.42, 0.78, 0.34), (0.86, 0.96, 0.62)]),
                build_lut([(0.04, 0.16, 0.18), (0.10, 0.36, 0.26), (0.24, 0.60, 0.32), (0.58, 0.84, 0.42), (0.96, 0.98, 0.74)]),
                build_lut([(0.04, 0.18, 0.22), (0.08, 0.40, 0.36), (0.18, 0.64, 0.48), (0.48, 0.86, 0.66), (0.88, 0.98, 0.90)]),
            ],
            mid_trunk_lut=build_lut([(0.10, 0.08, 0.12), (0.24, 0.16, 0.18), (0.44, 0.30, 0.26), (0.68, 0.48, 0.38), (0.92, 0.74, 0.60)]),
            city_wall_mult=np.array([1.45, 1.48, 1.38], dtype=np.float32),
            city_ambient_add=np.array([0.22, 0.24, 0.26], dtype=np.float32),
            window_intensity=0.10,
            neon_intensity=0.18,
            beacon_intensity=0.0,
            tiki_intensity=0.0,
            mote_col=np.array([1.00, 1.00, 0.94], dtype=np.float32),
            mote_alpha=0.80,
            bloom_thresh=0.82,
            bloom_strength=0.24,
        ),
        "evening": TimeTheme(
            name="evening",
            sun_xy=(136.0, 64.0),
            sun_r=15.0,
            is_moon=False,
            sky_lut=build_lut([
                (0.06, 0.04, 0.20),  # deep twilight indigo
                (0.28, 0.06, 0.40),  # rich Vice City purple
                (0.72, 0.16, 0.50),  # hot magenta-pink
                (0.98, 0.38, 0.22),  # vivid sunset tangerine-orange
                (1.00, 0.68, 0.24),  # glowing amber-orange horizon
            ]),
            sun_core=np.array([1.00, 0.94, 0.66], dtype=np.float32),
            sun_edge=np.array([1.00, 0.36, 0.18], dtype=np.float32),
            sun_glow=np.array([0.54, 0.20, 0.12], dtype=np.float32),
            ray_col=np.array([1.00, 0.72, 0.44], dtype=np.float32),
            ray_strength=0.27,
            cloud_dark=np.array([0.16, 0.07, 0.28], dtype=np.float32),
            cloud_mid=np.array([0.62, 0.20, 0.44], dtype=np.float32),
            cloud_lit=np.array([1.00, 0.56, 0.30], dtype=np.float32),
            cloud_density=0.94,
            star_alpha=0.52,
            water_lut=build_lut([
                (0.04, 0.08, 0.32),  # deep twilight cobalt-blue
                (0.14, 0.12, 0.48),  # royal blue-purple
                (0.46, 0.14, 0.52),  # orchid purple-pink
                (0.94, 0.36, 0.28),  # fiery orange-coral reflection
                (1.00, 0.88, 0.70),  # shiny golden-white sparkle crest
            ]),
            water_sky_mix=0.20,
            water_crest_col=np.array([0.34, 0.18, 0.42], dtype=np.float32),
            water_shine_col=np.array([1.00, 0.92, 0.78], dtype=np.float32),
            foam_outer=np.array([0.66, 0.84, 1.00], dtype=np.float32),
            foam_inner=np.array([1.00, 0.88, 0.94], dtype=np.float32),
            sand_lut=build_lut([
                (0.09, 0.11, 0.32),  # cool twilight blue shadow
                (0.24, 0.14, 0.42),  # deep purple sand
                (0.54, 0.20, 0.48),  # pink-purple sunset sand
                (0.86, 0.38, 0.40),  # warm coral-orange sand glow
                (1.00, 0.62, 0.46),  # bright orange-pink shore highlight
            ]),
            sand_trough_tint=np.array([0.04, 0.12, 0.40], dtype=np.float32),
            mid_leaf_luts=[
                build_lut([(0.03, 0.03, 0.10), (0.07, 0.10, 0.22), (0.14, 0.24, 0.30), (0.34, 0.44, 0.40), (0.76, 0.68, 0.58)]),
                build_lut([(0.04, 0.03, 0.12), (0.14, 0.12, 0.26), (0.36, 0.26, 0.36), (0.82, 0.42, 0.42), (1.00, 0.72, 0.48)]),
                build_lut([(0.04, 0.04, 0.14), (0.08, 0.18, 0.32), (0.16, 0.42, 0.50), (0.38, 0.74, 0.76), (0.78, 0.96, 0.98)]),
            ],
            mid_trunk_lut=build_lut([(0.06, 0.03, 0.10), (0.16, 0.08, 0.18), (0.36, 0.16, 0.22), (0.68, 0.30, 0.26), (0.98, 0.56, 0.34)]),
            city_wall_mult=np.array([0.96, 0.88, 0.96], dtype=np.float32),
            city_ambient_add=np.array([0.00, 0.00, 0.00], dtype=np.float32),
            window_intensity=0.95,
            neon_intensity=1.08,
            beacon_intensity=1.0,
            tiki_intensity=1.0,
            mote_col=np.array([1.00, 0.86, 0.68], dtype=np.float32),
            mote_alpha=0.90,
            bloom_thresh=0.76,
            bloom_strength=0.32,
        ),
        "night": TimeTheme(
            name="night",
            sun_xy=(124.0, 26.0),
            sun_r=9.5,
            is_moon=True,
            sky_lut=build_lut([
                (0.01, 0.02, 0.07),  # deep velvet midnight
                (0.03, 0.04, 0.14),  # dark cosmic sapphire
                (0.06, 0.06, 0.22),  # midnight navy-indigo
                (0.10, 0.08, 0.28),  # peaceful night horizon
                (0.16, 0.10, 0.34),  # subtle city-lit night air
            ]),
            sun_core=np.array([0.98, 0.99, 1.00], dtype=np.float32),
            sun_edge=np.array([0.74, 0.82, 0.98], dtype=np.float32),
            sun_glow=np.array([0.16, 0.22, 0.42], dtype=np.float32),
            ray_col=np.array([0.82, 0.90, 1.00], dtype=np.float32),
            ray_strength=0.25,
            cloud_dark=np.array([0.03, 0.04, 0.12], dtype=np.float32),
            cloud_mid=np.array([0.10, 0.10, 0.24], dtype=np.float32),
            cloud_lit=np.array([0.52, 0.60, 0.86], dtype=np.float32),
            cloud_density=0.82,
            star_alpha=1.0,
            water_lut=build_lut([
                (0.01, 0.03, 0.14),  # deep midnight ocean
                (0.03, 0.08, 0.26),  # dark sapphire waves
                (0.08, 0.12, 0.36),  # moonlit cobalt
                (0.30, 0.34, 0.62),  # silver-blue moon shimmer
                (0.96, 0.98, 1.00),  # shiny pure-white moon sparkles
            ]),
            water_sky_mix=0.14,
            water_crest_col=np.array([0.16, 0.26, 0.48], dtype=np.float32),
            water_shine_col=np.array([0.96, 0.98, 1.00], dtype=np.float32),
            foam_outer=np.array([0.46, 0.76, 0.98], dtype=np.float32),
            foam_inner=np.array([0.94, 0.96, 1.00], dtype=np.float32),
            sand_lut=build_lut([
                (0.03, 0.04, 0.14),  # deep night shadow
                (0.06, 0.07, 0.22),  # midnight navy sand
                (0.12, 0.10, 0.28),  # cool violet-blue sand
                (0.24, 0.18, 0.38),  # moonlit beach sand
                (0.46, 0.36, 0.56),  # silver-moon shoreline highlight
            ]),
            sand_trough_tint=np.array([0.02, 0.05, 0.18], dtype=np.float32),
            mid_leaf_luts=[
                build_lut([(0.02, 0.02, 0.08), (0.04, 0.06, 0.16), (0.07, 0.14, 0.24), (0.16, 0.30, 0.42), (0.44, 0.68, 0.84)]),
                build_lut([(0.02, 0.02, 0.09), (0.05, 0.06, 0.18), (0.12, 0.12, 0.28), (0.32, 0.20, 0.44), (0.72, 0.44, 0.74)]),
                build_lut([(0.02, 0.03, 0.10), (0.04, 0.10, 0.22), (0.09, 0.26, 0.40), (0.24, 0.58, 0.76), (0.60, 0.92, 1.00)]),
            ],
            mid_trunk_lut=build_lut([(0.02, 0.02, 0.07), (0.06, 0.04, 0.14), (0.12, 0.08, 0.20), (0.24, 0.18, 0.34), (0.52, 0.54, 0.78)]),
            city_wall_mult=np.array([0.52, 0.52, 0.66], dtype=np.float32),
            city_ambient_add=np.array([0.00, 0.00, 0.00], dtype=np.float32),
            window_intensity=1.08,
            neon_intensity=1.26,
            beacon_intensity=1.10,
            tiki_intensity=1.15,
            mote_col=np.array([0.92, 0.96, 1.00], dtype=np.float32),
            mote_alpha=1.0,
            bloom_thresh=0.72,
            bloom_strength=0.36,
        ),
    }


def lerp_theme(a: TimeTheme, b: TimeTheme, u: float) -> TimeTheme:
    """Smoothly interpolate two TimeTheme objects for seamless time-of-day crossfades."""
    if u <= 0.001:
        return a
    if u >= 0.999:
        return b
    v = 1.0 - u
    return TimeTheme(
        name=f"{a.name}->{b.name}",
        sun_xy=(a.sun_xy[0] * v + b.sun_xy[0] * u, a.sun_xy[1] * v + b.sun_xy[1] * u),
        sun_r=a.sun_r * v + b.sun_r * u,
        is_moon=b.is_moon if u > 0.5 else a.is_moon,
        sky_lut=a.sky_lut * v + b.sky_lut * u,
        sun_core=a.sun_core * v + b.sun_core * u,
        sun_edge=a.sun_edge * v + b.sun_edge * u,
        sun_glow=a.sun_glow * v + b.sun_glow * u,
        ray_col=a.ray_col * v + b.ray_col * u,
        ray_strength=a.ray_strength * v + b.ray_strength * u,
        cloud_dark=a.cloud_dark * v + b.cloud_dark * u,
        cloud_mid=a.cloud_mid * v + b.cloud_mid * u,
        cloud_lit=a.cloud_lit * v + b.cloud_lit * u,
        cloud_density=a.cloud_density * v + b.cloud_density * u,
        star_alpha=a.star_alpha * v + b.star_alpha * u,
        water_lut=a.water_lut * v + b.water_lut * u,
        water_sky_mix=a.water_sky_mix * v + b.water_sky_mix * u,
        water_crest_col=a.water_crest_col * v + b.water_crest_col * u,
        water_shine_col=a.water_shine_col * v + b.water_shine_col * u,
        foam_outer=a.foam_outer * v + b.foam_outer * u,
        foam_inner=a.foam_inner * v + b.foam_inner * u,
        sand_lut=a.sand_lut * v + b.sand_lut * u,
        sand_trough_tint=a.sand_trough_tint * v + b.sand_trough_tint * u,
        mid_leaf_luts=[a.mid_leaf_luts[i] * v + b.mid_leaf_luts[i] * u for i in range(3)],
        mid_trunk_lut=a.mid_trunk_lut * v + b.mid_trunk_lut * u,
        city_wall_mult=a.city_wall_mult * v + b.city_wall_mult * u,
        city_ambient_add=a.city_ambient_add * v + b.city_ambient_add * u,
        window_intensity=a.window_intensity * v + b.window_intensity * u,
        neon_intensity=a.neon_intensity * v + b.neon_intensity * u,
        beacon_intensity=a.beacon_intensity * v + b.beacon_intensity * u,
        tiki_intensity=a.tiki_intensity * v + b.tiki_intensity * u,
        mote_col=a.mote_col * v + b.mote_col * u,
        mote_alpha=a.mote_alpha * v + b.mote_alpha * u,
        bloom_thresh=a.bloom_thresh * v + b.bloom_thresh * u,
        bloom_strength=a.bloom_strength * v + b.bloom_strength * u,
    )


# ---------------------------------------------------------------------------
# Precomputed static geometry & Miami architectural scene
# ---------------------------------------------------------------------------
@dataclass
class NeonSource:
    x: float
    y: float
    color: np.ndarray
    radius: float
    strength: float


class ViceCityScene:
    """Precomputed grids, tileable procedural textures, and Miami architecture."""

    def __init__(self) -> None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.XX = xx
        self.YY = yy
        self.h = cell_hash(xx, yy, 11)
        self.h2 = cell_hash(xx, yy, 37)
        self.h3 = cell_hash(xx, yy, 73)

        # 64x64 tileable fBm tables (wrap cleanly every 64 texels for seamless loops)
        self.CLOUDS = make_fbm_table(64, octaves=4, seed=5)
        self.WATER = make_fbm_table(64, octaves=4, seed=19)
        self.FOLIAGE = make_fbm_table(64, octaves=4, seed=41)
        self.SAND = make_fbm_table(64, octaves=4, seed=67)
        self.STUCCO = make_fbm_table(64, octaves=3, seed=91)

        self.boardwalk_y = boardwalk_curve(xx)
        self.shore_y = shore_curve(xx)

        self.star_mask, self.star_phase, self.star_color = self._build_stars()

        (
            self.city_mask,
            self.city_base_col,
            self.win_mask,
            self.win_seed,
            self.win_tint,
            self.neon_mask,
            self.neon_col,
            self.neon_seed,
            self.beacon_xy,
            self.neon_sources,
            self.refl_columns,
        ) = self._build_city()

        self.neon_bloom = self._build_neon_bloom()
        self.water_refl_field = self._build_water_refl_field()
        self.sand_b, self.sand_trough = self._build_beach_fields()
        self.palms = self._define_palms()

    def _build_stars(self):
        mask = (self.YY < 50) & (self.h > 0.985)
        phase = self.h2 * 6.28318
        col = np.where(
            self.h3[..., None] > 0.55,
            np.array([0.92, 0.96, 1.00], dtype=np.float32),
            np.array([1.00, 0.92, 0.98], dtype=np.float32),
        )
        return mask, phase, col

    def _draw_pixel_text(self, canvas_mask, canvas_col, text: str, x0: int, y0: int, col):
        cx = x0
        for ch in text:
            glyph = FONT_3X5.get(ch)
            if glyph is None:
                cx += 2
                continue
            for ry, row in enumerate(glyph):
                for rx, bit in enumerate(row):
                    if bit == "1":
                        px, py = cx + rx, y0 + ry
                        if 0 <= px < W and 0 <= py < H:
                            canvas_mask[py, px] = True
                            canvas_col[py, px] = col
            cx += 4

    def _build_city(self):
        xx, yy = self.XX, self.YY
        city_mask = np.zeros((H, W), dtype=bool)
        city_col = np.zeros((H, W, 3), dtype=np.float32)
        win_mask = np.zeros((H, W), dtype=bool)
        win_seed = np.zeros((H, W), dtype=np.float32)
        win_tint = np.zeros((H, W, 3), dtype=np.float32)
        neon_mask = np.zeros((H, W), dtype=bool)
        neon_col = np.zeros((H, W, 3), dtype=np.float32)
        neon_seed = np.zeros((H, W), dtype=np.float32)
        beacon_xy: list[tuple[int, int, float]] = []
        neon_sources: list[NeonSource] = []
        refl_columns: list[tuple[float, float, np.ndarray]] = []

        stucco = tex(self.STUCCO, xx * 1.1, yy * 1.1)

        # --- Layer 1: Downtown Miami High-Rise Towers ---
        towers = [
            (2, 17, 24, "stepped", NEON_CYAN),
            (16, 30, 15, "spire", NEON_PINK),
            (29, 44, 26, "glass", NEON_PURPLE),
            (42, 57, 18, "crown", NEON_CYAN),
            (56, 69, 29, "stepped", NEON_PINK),
            (68, 82, 21, "spire", NEON_GOLD),
            (81, 95, 31, "glass", NEON_CYAN),
            (94, 104, 42, "stepped", NEON_ORANGE),
        ]
        for idx, (x0, x1, top_y, style, accent) in enumerate(towers):
            base_y = int(boardwalk_curve((x0 + x1) * 0.5))
            mid_x = (x0 + x1) // 2
            body = (xx >= x0) & (xx <= x1) & (yy >= top_y) & (yy <= base_y)

            if style == "stepped":
                body &= ~((yy < top_y + 5) & ((xx < x0 + 2) | (xx > x1 - 2)))
                body &= ~((yy < top_y + 2) & ((xx < x0 + 4) | (xx > x1 - 4)))
            elif style == "spire":
                body &= ~((yy < top_y + 5) & ((xx < x0 + 3) | (xx > x1 - 3)))
                spire = (np.abs(xx - mid_x) < 0.6) & (yy >= top_y - 6) & (yy < top_y)
                body |= spire
                beacon_xy.append((mid_x, top_y - 7, idx * 1.3))
            elif style == "crown":
                body &= ~((yy < top_y + 4) & ((xx < x0 + 2) | (xx > x1 - 2)))
                beacon_xy.append((mid_x, top_y - 1, idx * 1.1))
            elif style == "glass":
                body &= ~((yy < top_y + 3) & (xx > x1 - 2))

            grad_y = np.clip((yy - top_y) / max(1, base_y - top_y), 0.0, 1.0)
            right_rim = np.clip((xx - (x1 - 2)) / 2.5, 0.0, 1.0)
            glass_rib = 0.5 + 0.5 * np.sin((xx - x0) * 1.6)
            col = np.zeros((H, W, 3), dtype=np.float32)
            col[..., 0] = 0.08 + 0.06 * grad_y + 0.13 * right_rim + 0.03 * glass_rib + 0.03 * stucco
            col[..., 1] = 0.07 + 0.04 * grad_y + 0.08 * right_rim + 0.03 * glass_rib + 0.02 * stucco
            col[..., 2] = 0.19 + 0.08 * grad_y + 0.10 * right_rim + 0.05 * glass_rib + 0.03 * stucco

            city_mask |= body
            city_col[body] = col[body]

            crown_y = top_y + (5 if style in ("stepped", "spire") else 1)
            crown_line = body & (yy == crown_y)
            neon_mask |= crown_line
            neon_col[crown_line] = accent * 0.92
            neon_seed[crown_line] = idx * 0.7 + 1.0
            neon_sources.append(NeonSource(mid_x, crown_y, accent, 15.0, 0.20))

            wx = ((xx - x0) % 2 == 1) & (xx > x0) & (xx < x1)
            wy = ((yy - top_y) % 3 == 1) & (yy > top_y + 6) & (yy < base_y - 6)
            occ = cell_hash(xx, yy, 200 + idx) > 0.44
            w_m = body & wx & wy & occ
            win_mask |= w_m
            win_seed[w_m] = cell_hash(xx, yy, 300 + idx)[w_m]
            wh = self.h2
            wt = np.where(
                wh[..., None] < 0.45,
                np.array([1.00, 0.80, 0.44], dtype=np.float32),
                np.where(
                    wh[..., None] < 0.80,
                    np.array([0.46, 0.90, 1.00], dtype=np.float32),
                    np.array([1.00, 0.50, 0.78], dtype=np.float32),
                ),
            )
            win_tint[w_m] = wt[w_m]

        # --- Layer 2: Ocean Drive Art Deco Boutique Hotels ---
        hotels = [
            (0, 22, 53, (0.24, 0.18, 0.38), NEON_CYAN, NEON_PINK, ""),
            (23, 47, 50, (0.30, 0.18, 0.36), NEON_PINK, NEON_CYAN, ""),
            (48, 72, 41, (0.22, 0.19, 0.40), NEON_CYAN, NEON_PINK, "VICE"),
            (73, 94, 51, (0.28, 0.18, 0.38), NEON_PURPLE, NEON_GOLD, ""),
        ]

        for idx, (x0, x1, top_y, wall_rgb, trim_col, sign_col, sign_text) in enumerate(hotels):
            base_y = int(boardwalk_curve((x0 + x1) * 0.5))
            mid_x = (x0 + x1) // 2
            w_bw = x1 - x0

            fac = (xx >= x0) & (xx <= x1) & (yy >= top_y) & (yy <= base_y)
            if idx == 2:
                fin = (np.abs(xx - mid_x) <= 2) & (yy >= top_y - 7) & (yy < top_y)
                fac |= fin
            elif idx == 0:
                fac &= ~((yy < top_y + 3) & (xx > x1 - 3))
            elif idx == 1:
                fac &= ~((yy < top_y + 3) & ((xx < x0 + 3) | (xx > x1 - 3)))

            wall = np.zeros((H, W, 3), dtype=np.float32)
            base_c = np.array(wall_rgb, dtype=np.float32)
            right_lit = np.clip((xx - (x1 - 3)) / 3.0, 0.0, 1.0)
            porch_glow = np.exp(-np.abs(yy - (base_y - 2)) / 5.5)
            for c in range(3):
                wall[..., c] = (
                    base_c[c] * (0.88 + 0.22 * stucco)
                    + right_lit * (0.14 if c != 1 else 0.07)
                    + porch_glow * (0.14 if c != 1 else 0.07)
                )

            city_mask |= fac
            city_col[fac] = wall[fac]

            roof_trim = fac & ((yy == top_y + 2) | (yy == top_y + 3 if idx == 2 else False))
            neon_mask |= roof_trim
            neon_col[roof_trim] = trim_col
            neon_seed[roof_trim] = idx * 1.9 + 0.5

            pil_l = (xx == x0 + 2) & (yy >= top_y + 5) & (yy <= base_y - 5)
            pil_r = (xx == x1 - 2) & (yy >= top_y + 5) & (yy <= base_y - 5)
            pil = fac & (pil_l | pil_r)
            neon_mask |= pil
            neon_col[pil] = trim_col * 0.96
            neon_seed[pil] = idx * 2.3 + 3.1

            if idx == 2:
                center_stripe = fac & (xx == mid_x) & (yy >= top_y + 4) & (yy <= base_y - 7)
                neon_mask |= center_stripe
                neon_col[center_stripe] = NEON_PINK
                neon_seed[center_stripe] = 4.5

            lobby = fac & (yy >= base_y - 5) & (yy <= base_y - 1) & (xx > x0 + 2) & (xx < x1 - 2)
            arch = lobby & (((xx - x0) % 4) != 0)
            city_col[arch] = np.array([0.96, 0.56, 0.62], dtype=np.float32) * 0.88
            awning = fac & (yy == base_y - 6) & (xx > x0 + 1) & (xx < x1 - 1)
            neon_mask |= awning
            neon_col[awning] = sign_col
            neon_seed[awning] = idx * 1.4

            wy = ((yy - (top_y + 6)) % 4 < 2) & (yy >= top_y + 6) & (yy <= base_y - 9)
            wx = ((xx - (x0 + 4)) % 4 < 2) & (xx >= x0 + 4) & (xx <= x1 - 4)
            w_m = fac & wx & wy
            occ = cell_hash(np.floor((xx - x0) / 4), np.floor((yy - top_y) / 4), 500 + idx) > 0.28
            w_lit = w_m & occ
            w_dark = w_m & ~occ
            city_col[w_dark] = np.array([0.07, 0.05, 0.16], dtype=np.float32)
            win_mask |= w_lit
            win_seed[w_lit] = cell_hash(np.floor((xx - x0) / 4), np.floor((yy - top_y) / 4), 600 + idx)[w_lit]
            win_tint[w_lit] = np.where(
                win_seed[w_lit, None] > 0.45,
                np.array([1.00, 0.80, 0.46], dtype=np.float32),
                np.array([0.40, 0.92, 1.00], dtype=np.float32),
            )

            if sign_text:
                tw = len(sign_text) * 4 - 1
                sx = mid_x - tw // 2
                sy = top_y - 7
                sign_bg = (xx >= sx - 1) & (xx <= sx + tw) & (yy >= sy - 1) & (yy <= sy + 5)
                city_mask |= sign_bg
                city_col[sign_bg] = np.array([0.08, 0.04, 0.14], dtype=np.float32)
                self._draw_pixel_text(neon_mask, neon_col, sign_text, sx, sy, sign_col)
                neon_seed[sy : sy + 6, sx : sx + tw + 1] = idx * 3.7 + 7.2
                neon_sources.append(NeonSource(mid_x, sy + 2, sign_col, 24.0, 0.42))
            elif idx == 3:
                dy0 = top_y - 4
                for dx_d, dy_d in [
                    (0, -3), (-1, -2), (1, -2), (-2, -1), (2, -1),
                    (-1, 0), (1, 0), (0, 1), (0, -1),
                ]:
                    px, py = mid_x + dx_d, dy0 + dy_d
                    if 0 <= px < W and 0 <= py < H:
                        neon_mask[py, px] = True
                        neon_col[py, px] = NEON_GOLD if (dx_d == 0 and dy_d == -1) else NEON_PINK
                        neon_seed[py, px] = 5.5
                neon_sources.append(NeonSource(mid_x, dy0 - 1, NEON_PINK, 20.0, 0.34))

            neon_sources.append(NeonSource(mid_x, (top_y + base_y) * 0.5, trim_col, 22.0, 0.28))
            neon_sources.append(NeonSource(mid_x, base_y - 2, sign_col, 16.0, 0.32))
            if x1 > 70:
                refl_columns.append((float(mid_x + 4), w_bw * 0.50, trim_col))
                refl_columns.append((float(mid_x + 8), w_bw * 0.36, sign_col))

        # --- Layer 3: Ocean Drive Boardwalk & Streetlamps ---
        bw_top = self.boardwalk_y
        bw_mask = (xx <= 96) & (yy >= bw_top) & (yy <= bw_top + 4)
        city_mask |= bw_mask
        bw_shade = np.clip((yy - bw_top) / 4.0, 0.0, 1.0)
        bw_c = np.zeros((H, W, 3), dtype=np.float32)
        bw_c[..., 0] = 0.24 - 0.09 * bw_shade
        bw_c[..., 1] = 0.16 - 0.06 * bw_shade
        bw_c[..., 2] = 0.38 - 0.12 * bw_shade
        city_col[bw_mask] = bw_c[bw_mask]

        for lx in range(18, 94, 15):
            ly = int(boardwalk_curve(lx))
            pole = (xx == lx) & (yy >= ly - 4) & (yy <= ly + 1)
            city_mask |= pole
            city_col[pole] = np.array([0.14, 0.10, 0.24], dtype=np.float32)
            lamp_col = NEON_CYAN if (lx // 15) % 2 == 0 else NEON_PINK
            neon_mask[ly - 5, lx] = True
            neon_col[ly - 5, lx] = lamp_col
            neon_sources.append(NeonSource(float(lx), float(ly - 4), lamp_col, 14.0, 0.32))

        # --- Layer 4: Classic Miami Lifeguard Tower & Striped Beach Umbrella ---
        tx0, ty0 = 58, 108
        stilts = ((xx == tx0 + 1) | (xx == tx0 + 8)) & (yy >= ty0 + 5) & (yy <= ty0 + 9)
        stairs = (xx >= tx0 - 3) & (xx < tx0) & (yy == np.round(ty0 + 9 - (xx - (tx0 - 3))))
        city_mask |= stilts | stairs
        city_col[stilts | stairs] = np.array([0.22, 0.14, 0.26], dtype=np.float32)
        cabin = (xx >= tx0) & (xx <= tx0 + 9) & (yy >= ty0) & (yy <= ty0 + 5)
        city_mask |= cabin
        city_col[cabin] = np.array([0.22, 0.70, 0.82], dtype=np.float32)
        rail = (xx >= tx0 - 1) & (xx <= tx0 + 10) & (yy == ty0 + 5)
        city_mask |= rail
        city_col[rail] = np.array([0.94, 0.42, 0.70], dtype=np.float32)
        roof = (xx >= tx0 - 1) & (xx <= tx0 + 10) & (yy >= ty0 - 2) & (yy < ty0)
        roof &= ~((yy == ty0 - 2) & ((xx < tx0 + 1) | (xx > tx0 + 8)))
        city_mask |= roof
        city_col[roof] = np.array([0.96, 0.36, 0.64], dtype=np.float32)
        lg_win = (xx >= tx0 + 3) & (xx <= tx0 + 6) & (yy >= ty0 + 1) & (yy <= ty0 + 3)
        win_mask |= lg_win
        win_seed[lg_win] = 0.5
        win_tint[lg_win] = np.array([1.00, 0.86, 0.50], dtype=np.float32)
        neon_sources.append(NeonSource(float(tx0 + 4), float(ty0 + 2), NEON_GOLD, 12.0, 0.20))

        ux, uy = 82, 114
        pole_u = (xx == ux) & (yy >= uy) & (yy <= uy + 5)
        city_mask |= pole_u
        city_col[pole_u] = np.array([0.26, 0.18, 0.34], dtype=np.float32)
        canopy_u = (
            (yy >= uy - 2)
            & (yy <= uy)
            & (np.abs(xx - ux) <= (3 + (yy - (uy - 2))))
        )
        city_mask |= canopy_u
        stripe_u = ((xx - ux) % 2) == 0
        city_col[canopy_u & stripe_u] = np.array([0.96, 0.34, 0.66], dtype=np.float32)
        city_col[canopy_u & ~stripe_u] = np.array([0.34, 0.88, 0.98], dtype=np.float32)

        return (
            city_mask,
            city_col,
            win_mask,
            win_seed,
            win_tint,
            neon_mask,
            neon_col,
            neon_seed,
            beacon_xy,
            neon_sources,
            refl_columns,
        )

    def _build_neon_bloom(self) -> np.ndarray:
        bloom = np.zeros((H, W, 3), dtype=np.float32)
        for src in self.neon_sources:
            d = np.hypot(self.XX - src.x, self.YY - src.y)
            falloff = np.exp(-d / (src.radius * 0.42)) * src.strength
            bloom += falloff[..., None] * src.color[None, None, :]
        return np.clip(bloom, 0.0, 0.88)

    def _build_water_refl_field(self) -> np.ndarray:
        field = np.zeros((H, W, 3), dtype=np.float32)
        vert_fade = np.exp(-np.maximum(0.0, self.YY - HORIZON_Y) / 28.0)
        for rx, rw, rcol in self.refl_columns:
            col_env = np.exp(-((self.XX - rx) / max(2.5, rw)) ** 2)
            field += (col_env * vert_fade * 0.44)[..., None] * rcol[None, None, :]
        return field

    def _build_beach_fields(self) -> tuple[np.ndarray, np.ndarray]:
        xx, yy = self.XX, self.YY
        sand_tex = tex(self.SAND, xx * 1.4, yy * 1.9)
        dune_tex = tex(self.CLOUDS, xx * 0.45, yy * 0.9)
        ripple = 0.5 + 0.5 * np.sin(yy * 0.55 + sand_tex * 5.0 + xx * 0.06)
        dist_shore = np.maximum(0.0, yy - self.shore_y)

        sun_wash = np.exp(-np.hypot(xx - 122.0, yy - 96.0) / 82.0)
        b = (
            0.28
            + 0.26 * sun_wash
            + 0.20 * (sand_tex - 0.5)
            + 0.16 * (dune_tex - 0.45)
            + 0.14 * ripple
            + 0.14 * np.exp(-dist_shore / 18.0)
        )
        left_shadow = np.exp(-((xx - 16.0) / 25.0) ** 2 - ((yy - 134.0) / 14.0) ** 2)
        right_shadow = np.exp(-((xx - 178.0) / 24.0) ** 2 - ((yy - 140.0) / 12.0) ** 2)
        tower_shadow = np.exp(-((xx - 59.0) / 8.0) ** 2 - ((yy - 119.0) / 3.0) ** 2)
        umb_shadow = np.exp(-((xx - 80.0) / 5.0) ** 2 - ((yy - 120.0) / 2.2) ** 2)
        b = b - 0.22 * left_shadow - 0.18 * right_shadow - 0.24 * tower_shadow - 0.20 * umb_shadow
        trough = np.clip(0.38 - b, 0.0, 0.35)
        return np.clip(b, 0.0, 1.0), trough

    def _define_palms(self):
        """
        Closest foreground palms (`closest=True`) are rendered completely black
        as crisp dramatic silhouettes; midground boardwalk palms catch atmospheric light.
        """
        return [
            {
                "base": (29.0, 86.0),
                "ctrl": (32.0, 72.0),
                "tip": (35.0, 58.0),
                "r0": 1.3,
                "r1": 0.65,
                "rings": 13,
                "coconuts": 2,
                "fronds": 7,
                "flen": 12.0,
                "weight": (0.42, 0.33, 0.25),
                "sway": 0.65,
                "phase": 0.4,
                "scale": 0.58,
                "closest": False,
            },
            {
                "base": (74.0, 81.0),
                "ctrl": (77.0, 69.0),
                "tip": (81.0, 57.0),
                "r0": 1.3,
                "r1": 0.65,
                "rings": 13,
                "coconuts": 2,
                "fronds": 7,
                "flen": 11.5,
                "weight": (0.32, 0.43, 0.25),
                "sway": 0.72,
                "phase": 1.6,
                "scale": 0.56,
                "closest": False,
            },
            {
                "base": (93.0, 80.0),
                "ctrl": (97.0, 68.0),
                "tip": (102.0, 56.0),
                "r0": 1.2,
                "r1": 0.60,
                "rings": 12,
                "coconuts": 2,
                "fronds": 7,
                "flen": 11.0,
                "weight": (0.30, 0.45, 0.25),
                "sway": 0.78,
                "phase": 2.5,
                "scale": 0.54,
                "closest": False,
            },
            # Closest foreground coconut palms — COMPLETELY BLACK silhouettes
            {
                "base": (16.0, 147.0),
                "ctrl": (14.0, 114.0),
                "tip": (11.0, 81.0),
                "r0": 2.6,
                "r1": 1.1,
                "rings": 18,
                "coconuts": 4,
                "fronds": 10,
                "flen": 21.5,
                "weight": (1.0, 0.0, 0.0),
                "sway": 1.05,
                "phase": 1.1,
                "scale": 0.85,
                "closest": True,
            },
            {
                "base": (6.0, 149.0),
                "ctrl": (7.0, 84.0),
                "tip": (12.0, 18.0),
                "r0": 3.8,
                "r1": 1.5,
                "rings": 25,
                "coconuts": 5,
                "fronds": 12,
                "flen": 28.5,
                "weight": (1.0, 0.0, 0.0),
                "sway": 1.25,
                "phase": 0.0,
                "scale": 1.0,
                "closest": True,
            },
            {
                "base": (188.0, 148.0),
                "ctrl": (176.0, 116.0),
                "tip": (162.0, 82.0),
                "r0": 2.4,
                "r1": 1.0,
                "rings": 17,
                "coconuts": 4,
                "fronds": 10,
                "flen": 20.5,
                "weight": (1.0, 0.0, 0.0),
                "sway": 1.0,
                "phase": 3.1,
                "scale": 0.82,
                "closest": True,
            },
            {
                "base": (190.0, 149.0),
                "ctrl": (180.0, 86.0),
                "tip": (158.0, 26.0),
                "r0": 4.2,
                "r1": 1.6,
                "rings": 26,
                "coconuts": 5,
                "fronds": 13,
                "flen": 35.0,
                "weight": (1.0, 0.0, 0.0),
                "sway": 1.35,
                "phase": 2.0,
                "scale": 1.05,
                "closest": True,
            },
        ]


# ---------------------------------------------------------------------------
# Frame Renderer
# ---------------------------------------------------------------------------
class ViceCityRenderer:
    """Animates and composites all layers for any time-of-day TimeTheme."""

    def __init__(self, scene: ViceCityScene) -> None:
        self.scene = scene
        self.themes = build_themes()
        self.last_sparkles = 0
        self.last_wind_deg = 0.0
        self.last_mode = "evening"

    def resolve_theme(self, mode: str, cycle: bool, t: float) -> TimeTheme:
        if not cycle:
            return self.themes[mode]
        phase = (t / 10.0) % 4.0
        i0 = int(phase) % 4
        i1 = (i0 + 1) % 4
        frac = phase - int(phase)
        u = frac * frac * (3.0 - 2.0 * frac)
        return lerp_theme(self.themes[MODES[i0]], self.themes[MODES[i1]], u)

    def render(
        self,
        t: float,
        mode: str = "evening",
        cycle: bool = False,
        loop_dur: float = LOOP_DUR,
    ) -> np.ndarray:
        S = self.scene
        TH = self.resolve_theme(mode, cycle, t)
        self.last_mode = TH.name
        XX, YY = S.XX, S.YY
        w_ang = 2.0 * math.pi * (t / loop_dur)
        wd = wind(t, loop_dur)
        self.last_wind_deg = wd * 4.8

        sun_x, sun_y = TH.sun_xy
        sun_dist = np.hypot(XX - sun_x, YY - sun_y)

        # Precompute per-frame foliage noise & gentle shimmer once for midground palms
        self._frame_foliage = tex(S.FOLIAGE, XX * 1.2 + wd * 1.0, YY * 1.2)
        self._frame_sun_backlit = np.exp(-sun_dist / 78.0)

        # 1. Clear Deep Sky + luminous sun/moon corona + smooth twinkling stars
        v_sky = np.clip(YY / (HORIZON_Y + 3.0), 0.0, 1.0)
        img = ramp(v_sky**0.94, TH.sky_lut)
        glow = np.exp(-sun_dist / 46.0)[..., None]
        img = np.clip(img + glow * TH.sun_glow[None, None, :], 0.0, 1.0)

        if TH.star_alpha > 0.01:
            twinkle = 0.45 + 0.55 * np.sin(w_ang * 2.0 + S.star_phase)
            sm = S.star_mask & (sun_dist > TH.sun_r + 7.0)
            img[sm] = np.clip(
                img[sm] + S.star_color[sm] * (twinkle[sm, None] * TH.star_alpha * 0.90),
                0.0,
                1.0,
            )

        # 2. Radiant Luminous Sun / Moon
        corona = np.exp(-np.maximum(0.0, sun_dist - TH.sun_r) / 9.0) * (YY <= HORIZON_Y + 2)
        img = np.clip(img + corona[..., None] * TH.sun_glow[None, None, :] * 0.78, 0.0, 1.0)
        sun_mask = (sun_dist <= TH.sun_r + 1.0) & (YY <= HORIZON_Y + 2)
        if np.any(sun_mask):
            edge_a = np.clip(TH.sun_r + 0.6 - sun_dist[sun_mask], 0.0, 1.0)
            radial = np.clip(sun_dist[sun_mask] / max(1.0, TH.sun_r), 0.0, 1.0)
            disk_col = (
                TH.sun_core[None, :] * (1.0 - radial[:, None] ** 1.35)
                + TH.sun_edge[None, :] * (radial[:, None] ** 1.35)
            )
            if TH.is_moon:
                mare = tex(S.CLOUDS, XX[sun_mask] * 2.8 + 12.0, YY[sun_mask] * 2.8 + 7.0)
                disk_col *= (0.78 + 0.25 * mare)[:, None]
            img[sun_mask] = img[sun_mask] * (1.0 - edge_a[:, None]) + disk_col * edge_a[:, None]

        # 3. 3D Volumetric Painterly Clouds (looping seamlessly every `loop_dur`)
        self._draw_clouds(img, t, loop_dur, TH, sun_x, sun_y, sun_dist)

        # 4. Peaceful Heavenly Radial Sunbeams / Moonbeams (like lakeside.py)
        if TH.ray_strength > 0.01:
            theta = np.arctan2(YY - sun_y, XX - sun_x)
            # Fan shafts gently outward & downward from the sun/moon
            fan = (
                0.55 * np.sin(theta * 11.0 + 0.35 * math.sin(w_ang))
                + 0.45 * np.sin(theta * 19.0 - 0.25 * math.cos(w_ang) + 1.2)
            )
            shafts = np.clip(fan, 0.0, 1.0) ** 1.45
            ray_env = (
                np.exp(-sun_dist / 125.0)
                * np.clip((YY - (sun_y - 12.0)) / 32.0, 0.0, 1.0)
                * (YY < HORIZON_Y + 28)
            )
            img = np.clip(
                img + (shafts * ray_env * TH.ray_strength)[..., None] * TH.ray_col[None, None, :],
                0.0,
                1.0,
            )

        # 5. Ocean Waves, Shiny White Sun/Moon Pool, Neon Reflections & Surf
        tide = 1.8 * math.sin(w_ang + 0.0)
        # Spatially varying seamless wave surge
        tide_field = (
            1.7 * np.sin(w_ang + XX * 0.05)
            + 0.7 * np.sin(2.0 * w_ang - XX * 0.09)
        )
        dyn_shore = S.shore_y + tide_field
        sparkles = self._draw_ocean_and_surf(img, t, w_ang, loop_dur, dyn_shore, TH, sun_x)
        self.last_sparkles = sparkles

        # 6. Beach Sand + Wet Mirror Reflections
        self._draw_beach(img, t, loop_dur, dyn_shore, TH, sun_x)

        # 7. Miami Skyline & Ocean Drive Neon Art Deco Hotels
        self._draw_city(img, w_ang, TH)

        # 8. Peaceful glowing white & light-gold heavenly motes (behind closest black palms)
        self._draw_motes(img, w_ang, TH)

        # 9. Midground Atmospheric Palms + Pure-Black Closest Foreground Coconut Palms
        self._draw_palms(img, t, w_ang, wd, TH, sun_x)

        # 10. Foreground dune grass, tiki torches & distant seabirds
        self._draw_atmosphere(img, w_ang, wd, TH, sun_x, sun_y)

        # 11. Crisp Shiny Specular Halation (high threshold = zero milky wash)
        return shiny_bloom(img, threshold=TH.bloom_thresh, strength=TH.bloom_strength)

    def _draw_clouds(
        self,
        img: np.ndarray,
        t: float,
        loop_dur: float,
        TH: TimeTheme,
        sun_x: float,
        sun_y: float,
        sun_dist: np.ndarray,
    ) -> None:
        S = self.scene
        sky_end = HORIZON_Y - 1
        gx = S.XX[:sky_end]
        gy = S.YY[:sky_end]
        # Scroll by exact texture period (64.0) over `loop_dur` so clouds drift seamlessly
        shift1 = 64.0 * (t / loop_dur)
        u1 = gx * 0.95 + shift1
        v1 = gy * 1.45 + 4.0
        c1 = tex(S.CLOUDS, u1, v1)
        c2 = tex(S.CLOUDS, gx * 1.65 + shift1 * 2.0 + 18.0, gy * 2.15 + 16.0)
        dens = 0.62 * c1 + 0.38 * c2

        sdx = 2.0 if sun_x > W * 0.5 else -2.0
        sdy = -1.5 if sun_y < HORIZON_Y * 0.6 else 1.2
        c_towards_sun = tex(S.CLOUDS, u1 + sdx, v1 + sdy)
        normal_lit = np.clip(0.5 + 2.4 * (c1 - c_towards_sun), 0.0, 1.0)

        band = (
            np.exp(-((gy - 20.0) / 16.0) ** 2) * 0.95
            + np.exp(-((gy - 44.0) / 11.0) ** 2) * 0.66
        )
        alpha = np.clip((dens * band - 0.27) * 2.45 * TH.cloud_density, 0.0, 0.86)
        cm = alpha > 0.02
        if not np.any(cm):
            return

        sun_prox = np.exp(-sun_dist[:sky_end] / 62.0)
        rim = np.clip(0.18 + 0.52 * sun_prox + 0.44 * normal_lit, 0.0, 1.0)
        c_col = (
            TH.cloud_dark[None, None, :] * (1.0 - rim[..., None])
            + TH.cloud_mid[None, None, :] * (0.46 * (1.0 - sun_prox[..., None]))
            + TH.cloud_lit[None, None, :] * (rim[..., None] * (0.34 + 0.66 * sun_prox[..., None]))
        )
        sub = img[:sky_end]
        a = alpha[cm, None]
        sub[cm] = sub[cm] * (1.0 - a) + np.clip(c_col[cm], 0.0, 1.0) * a

    def _draw_ocean_and_surf(
        self,
        img: np.ndarray,
        t: float,
        w_ang: float,
        loop_dur: float,
        dyn_shore: np.ndarray,
        TH: TimeTheme,
        sun_x: float,
    ) -> int:
        S = self.scene
        y0, x0 = HORIZON_Y, 82
        gx = S.XX[y0:, x0:]
        gy = S.YY[y0:, x0:]
        ds = dyn_shore[y0:, x0:]
        ocean = gy <= ds
        if not np.any(ocean):
            return 0

        depth = np.clip((gy - HORIZON_Y) / np.maximum(4.0, ds - HORIZON_Y), 0.0, 1.0)
        persp_y = (np.maximum(0.0, gy - HORIZON_Y) ** 0.72) * 3.8
        # Periodic 64-texel wave drift for 100% seamless animation
        w_shift = 64.0 * (t / loop_dur)
        w1 = tex(S.WATER, gx * 0.75 + w_shift, persp_y - w_shift)
        w2 = tex(S.WATER, gx * 1.25 - w_shift + 22.0, persp_y * 1.35 - w_shift)
        wave = 0.58 * w1 + 0.42 * w2

        sun_align = np.exp(-((gx - sun_x + (wave - 0.5) * 14.0) / (15.0 + 18.0 * depth)) ** 2)
        b = 0.14 + 0.24 * (1.0 - depth) + 0.36 * (wave - 0.38) + 0.46 * sun_align
        water_col = ramp(b, TH.water_lut)

        # Subtle sky reflection near horizon
        horizon_sky_col = TH.sky_lut[230]
        fresnel = ((1.0 - depth) ** 2.4) * TH.water_sky_mix
        water_col = water_col * (1.0 - fresnel[..., None]) + horizon_sky_col * fresnel[..., None]

        # Wave crest highlights
        crest = np.clip((wave - 0.56) * 2.3, 0.0, 1.0) * (0.35 + 0.45 * (1.0 - depth))
        water_col += crest[..., None] * TH.water_crest_col[None, None, :]

        # Heavenly shiny white-gold / silver reflection pool on the sunlit water crests
        shine_pool = sun_align * np.clip((wave - 0.42) * 2.6, 0.0, 1.0) * (
            0.55 + 0.45 * np.sin(persp_y * 1.6 - w_ang * 2.0 + w1 * 4.5) ** 2
        )
        shine_amt = np.clip(shine_pool * 1.15, 0.0, 0.92)[..., None]
        water_col = water_col * (1.0 - shine_amt * 0.75) + TH.water_shine_col[None, None, :] * shine_amt

        # Ocean Drive neon reflections on water
        if TH.neon_intensity > 0.08:
            shimmer = (0.48 + 0.52 * (w2 > 0.45))[..., None] * TH.neon_intensity
            water_col += S.water_refl_field[y0:, x0:] * shimmer

        # Smoothly pulsing pure-white water sparkles (no abrupt frame popping)
        sp_phase = np.sin(w_ang * 2.0 + S.h2[y0:, x0:] * 6.28318)
        sp_cand = ocean & (S.h[y0:, x0:] > (0.955 - 0.075 * sun_align)) & (wave > 0.42)
        sp_strength = np.where(sp_cand, np.maximum(0.0, sp_phase) ** 3.0, 0.0)
        water_col = np.clip(
            water_col + sp_strength[..., None] * np.array([1.00, 1.00, 1.00], dtype=np.float32) * 0.95,
            0.0,
            1.0,
        )

        # Secondary approaching wave crest + lacy curling shoreline surf foam
        dist_shore = ds - gy
        wave2 = (dist_shore > 6.5) & (dist_shore < 10.5) & (w1 > 0.58)
        water_col[wave2] = water_col[wave2] * 0.52 + TH.foam_outer * 0.48

        foam_band = dist_shore < (3.0 + 1.6 * (w2 - 0.3))
        foam_core = ocean & foam_band & (wave > 0.34)
        foam_col = np.where((dist_shore < 1.3)[..., None], TH.foam_inner, TH.foam_outer)
        water_col[foam_core] = water_col[foam_core] * 0.22 + foam_col[foam_core] * 0.78

        sub = img[y0:, x0:]
        sub[ocean] = np.clip(water_col[ocean], 0.0, 1.0)
        return int(np.count_nonzero(sp_strength > 0.35))

    def _draw_beach(
        self,
        img: np.ndarray,
        t: float,
        loop_dur: float,
        dyn_shore: np.ndarray,
        TH: TimeTheme,
        sun_x: float,
    ) -> None:
        S = self.scene
        y0 = HORIZON_Y
        gx = S.XX[y0:]
        gy = S.YY[y0:]
        ds = dyn_shore[y0:]
        beach = (gy > ds) | ((gx < 86.0) & (gy >= S.boardwalk_y[y0:] + 3.0))
        if not np.any(beach):
            return

        sand = ramp(S.sand_b[y0:], TH.sand_lut)
        sand = sand + S.sand_trough[y0:, :, None] * TH.sand_trough_tint[None, None, :]
        if TH.neon_intensity > 0.10:
            sand = sand + S.neon_bloom[y0:] * (0.42 * TH.neon_intensity)

        wet_d = np.maximum(0.0, gy - ds)
        wet = np.exp(-wet_d / 6.0) * (gx >= 82.0)
        w_tex = tex(S.WATER, gx * 0.9 + 64.0 * (t / loop_dur), gy * 1.4)
        wet_refl = (
            S.water_refl_field[y0:]
            * wet[..., None]
            * (0.4 + 0.4 * w_tex)[..., None]
            * (0.72 * TH.neon_intensity)
        )
        sun_wet = np.exp(-((gx - sun_x) / 30.0) ** 2) * wet * 0.32
        wet_refl += sun_wet[..., None] * TH.water_shine_col[None, None, :] * 0.55

        sand = sand * (1.0 - 0.36 * wet[..., None]) + wet_refl
        sub = img[y0:]
        sub[beach] = np.clip(sand[beach], 0.0, 1.0)

    def _draw_city(self, img: np.ndarray, w_ang: float, TH: TimeTheme) -> None:
        S = self.scene
        if TH.neon_intensity > 0.10:
            img[:] = np.clip(img + S.neon_bloom * (0.32 * TH.neon_intensity), 0.0, 1.0)

        cm = S.city_mask
        lit_city = np.clip(
            S.city_base_col * TH.city_wall_mult[None, None, :] + TH.city_ambient_add[None, None, :],
            0.0,
            1.0,
        )
        img[cm] = lit_city[cm]

        if TH.window_intensity > 0.05:
            wm = S.win_mask
            flicker = 0.84 + 0.16 * np.sin(w_ang * 2.0 + S.win_seed * 18.0)
            win_col = S.win_tint[wm] * (flicker[wm, None] * TH.window_intensity)
            img[wm] = np.clip(img[wm] * (1.0 - 0.72 * TH.window_intensity) + win_col, 0.0, 1.0)

        nm = S.neon_mask
        pulse = 0.88 + 0.12 * np.sin(w_ang * 3.0 + S.neon_seed * 3.0)
        pastel_trim = S.neon_col[nm] * 0.66 + np.array([0.30, 0.28, 0.32], dtype=np.float32)
        neon_glow = S.neon_col[nm] * pulse[nm, None] * TH.neon_intensity
        if TH.neon_intensity < 0.40:
            img[nm] = np.clip(pastel_trim * 0.80 + neon_glow * 0.35, 0.0, 1.0)
        else:
            img[nm] = np.clip(img[nm] * 0.22 + neon_glow, 0.0, 1.0)

        if TH.beacon_intensity > 0.05:
            for bx, by, ph in S.beacon_xy:
                if 0 <= bx < W and 0 <= by < H:
                    b_on = 0.5 + 0.5 * math.sin(w_ang * 2.0 + ph)
                    if b_on > 0.50:
                        img[by, bx] = np.clip(
                            img[by, bx] + np.array([1.00, 0.18, 0.34], dtype=np.float32) * b_on * TH.beacon_intensity,
                            0.0,
                            1.0,
                        )

    def _draw_palms(
        self, img: np.ndarray, t: float, w_ang: float, wd: float, TH: TimeTheme, sun_x: float
    ) -> None:
        for p in self.scene.palms:
            scale = p["scale"]
            closest = p["closest"]
            sway_amt = p["sway"] * wd
            bx, by = p["base"]
            cx, cy = p["ctrl"]
            tx0, ty0 = p["tip"]
            tx = tx0 + sway_amt * 1.9 * scale
            ty = ty0 + abs(sway_amt) * 0.25 * scale
            cx_s = cx + sway_amt * 0.65 * scale

            w0, w1, w2 = p["weight"]
            leaf_lut = (
                None
                if closest
                else (w0 * TH.mid_leaf_luts[0] + w1 * TH.mid_leaf_luts[1] + w2 * TH.mid_leaf_luts[2])
            )

            self._draw_palm_trunk(
                img, bx, by, cx_s, cy, tx, ty, p["r0"], p["r1"], p["rings"], scale, TH, sun_x, closest
            )
            self._draw_palm_fronds(
                img, tx, ty, p["fronds"], p["flen"], leaf_lut, p["phase"], w_ang, wd, scale, TH, closest
            )
            self._draw_coconuts(img, tx, ty + 2.2 * scale, p["coconuts"], scale, closest)

    def _draw_palm_trunk(
        self,
        img: np.ndarray,
        bx: float,
        by: float,
        cx: float,
        cy: float,
        tx: float,
        ty: float,
        r0: float,
        r1: float,
        rings: int,
        scale: float,
        TH: TimeTheme,
        sun_x: float,
        closest: bool,
    ) -> None:
        S = self.scene
        n_pts = 11
        s_pts = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
        px = (1 - s_pts) ** 2 * bx + 2 * (1 - s_pts) * s_pts * cx + s_pts**2 * tx
        py = (1 - s_pts) ** 2 * by + 2 * (1 - s_pts) * s_pts * cy + s_pts**2 * ty

        pad = int(math.ceil(r0 + 3))
        x0 = max(0, int(math.floor(min(px.min(), tx) - pad)))
        x1 = min(W, int(math.ceil(max(px.max(), tx) + pad)))
        y0 = max(0, int(math.floor(min(py.min(), ty) - pad)))
        y1 = min(H, int(math.ceil(max(py.max(), ty) + pad)))
        if x1 <= x0 or y1 <= y0:
            return

        gx = S.XX[y0:y1, x0:x1]
        gy = S.YY[y0:y1, x0:x1]

        ax, ay = px[:-1], py[:-1]
        vx, vy = px[1:] - ax, py[1:] - ay
        v2 = vx * vx + vy * vy + 1e-6

        dx = gx[None, ...] - ax[:, None, None]
        dy = gy[None, ...] - ay[:, None, None]
        u = np.clip((dx * vx[:, None, None] + dy * vy[:, None, None]) / v2[:, None, None], 0.0, 1.0)
        proj_x = ax[:, None, None] + u * vx[:, None, None]
        proj_y = ay[:, None, None] + u * vy[:, None, None]
        dist2 = (gx[None, ...] - proj_x) ** 2 + (gy[None, ...] - proj_y) ** 2

        best_idx = np.argmin(dist2, axis=0)
        yy_i, xx_i = np.ogrid[: y1 - y0, : x1 - x0]
        best_d2 = dist2[best_idx, yy_i, xx_i]
        best_u = u[best_idx, yy_i, xx_i]
        s_val = (best_idx + best_u) / (n_pts - 1)

        ring_phase = (s_val * rings) % 1.0
        rad = (r0 * (1.0 - s_val) + r1 * s_val) * (0.94 + 0.14 * ring_phase)
        on = best_d2 <= rad * rad
        if not np.any(on):
            return

        if closest:
            # Closest foreground palms are completely black silhouettes
            img[y0:y1, x0:x1][on] = 0.0
            return

        seg_vx = vx[best_idx]
        seg_vy = vy[best_idx]
        best_px = proj_x[best_idx, yy_i, xx_i]
        best_py = proj_y[best_idx, yy_i, xx_i]
        cross = (gx - best_px) * seg_vy - (gy - best_py) * seg_vx
        side = np.sign(cross)

        dist = np.sqrt(best_d2[on])
        lat = np.clip(dist / np.maximum(0.3, rad[on]), 0.0, 1.0) * side[on]
        sun_dir = 1.0 if tx < sun_x else -1.0
        sun_face = np.clip(0.5 + 0.5 * lat * sun_dir, 0.0, 1.0)
        ring_shadow = 0.28 + 0.72 * ring_phase[on]
        b = (0.15 + 0.56 * (sun_face**1.35) * ring_shadow + 0.12 * S.h[y0:y1, x0:x1][on]) * (
            0.72 + 0.28 * scale
        )
        img[y0:y1, x0:x1][on] = ramp(b, TH.mid_trunk_lut)

    def _draw_coconuts(
        self, img: np.ndarray, tx: float, ty: float, count: int, scale: float, closest: bool
    ) -> None:
        S = self.scene
        offsets = [
            (-2.0, 0.2, 2.7),
            (2.1, 0.3, 2.7),
            (0.0, 1.6, 2.9),
            (-1.2, 2.9, 2.5),
            (1.4, 2.8, 2.4),
        ]
        for i in range(min(count, len(offsets))):
            ox, oy, rad = offsets[i]
            cx = tx + ox * scale
            cy = ty + oy * scale
            r = max(1.2, rad * scale)
            x0, x1 = max(0, int(cx - r - 1)), min(W, int(cx + r + 2))
            y0, y1 = max(0, int(cy - r - 1)), min(H, int(cy + r + 2))
            if x1 <= x0 or y1 <= y0:
                continue
            dx = S.XX[y0:y1, x0:x1] - cx
            dy = S.YY[y0:y1, x0:x1] - cy
            on = (dx * dx + dy * dy) <= r * r
            if not np.any(on):
                continue
            if closest:
                img[y0:y1, x0:x1][on] = 0.0
            else:
                img[y0:y1, x0:x1][on] = np.array([0.14, 0.08, 0.12], dtype=np.float32)

    def _draw_palm_fronds(
        self,
        img: np.ndarray,
        tx: float,
        ty: float,
        n_fronds: int,
        flen: float,
        leaf_lut: np.ndarray | None,
        phase: float,
        w_ang: float,
        wd: float,
        scale: float,
        TH: TimeTheme,
        closest: bool,
    ) -> None:
        S = self.scene
        angles = np.linspace(-math.pi * 0.90, math.pi * 0.90, n_fronds)
        order = np.argsort(-np.abs(angles))
        n_pts = 8 if scale > 0.75 else 6
        s_grid = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)

        for idx in order:
            ang0 = float(angles[idx])
            flutter = 0.085 * wd + 0.045 * math.sin(w_ang * 2.0 + phase + idx * 0.9)
            ang = ang0 + flutter
            dir_x = math.sin(ang)
            dir_y = -math.cos(ang) * 0.76

            length = flen * (0.85 + 0.18 * math.sin(idx * 2.1 + phase))
            droop = (s_grid**1.75) * length * (0.36 + 0.18 * abs(dir_x))
            sx = tx + dir_x * length * s_grid + wd * (s_grid**1.6) * 2.2 * scale
            sy = ty + dir_y * length * s_grid + droop

            max_hang = (6.8 if scale > 0.75 else 3.8) * (0.85 + 0.25 * (1.0 - abs(dir_x)))
            pad = int(math.ceil(max_hang + 2.0))
            x0 = max(0, int(math.floor(sx.min() - pad)))
            x1 = min(W, int(math.ceil(sx.max() + pad)))
            y0 = max(0, int(math.floor(sy.min() - 3.0)))
            y1 = min(H, int(math.ceil(sy.max() + pad)))
            if x1 <= x0 or y1 <= y0:
                continue

            gx = S.XX[y0:y1, x0:x1]
            gy = S.YY[y0:y1, x0:x1]

            ax, ay = sx[:-1], sy[:-1]
            vx, vy = sx[1:] - ax, sy[1:] - ay
            v2 = vx * vx + vy * vy + 1e-6

            dx = gx[None, ...] - ax[:, None, None]
            dy = gy[None, ...] - ay[:, None, None]
            u = np.clip(
                (dx * vx[:, None, None] + dy * vy[:, None, None]) / v2[:, None, None],
                0.0,
                1.0,
            )
            px = ax[:, None, None] + u * vx[:, None, None]
            py = ay[:, None, None] + u * vy[:, None, None]
            dist2 = (gx[None, ...] - px) ** 2 + (gy[None, ...] - py) ** 2

            best_i = np.argmin(dist2, axis=0)
            yy_i, xx_i = np.ogrid[: y1 - y0, : x1 - x0]
            best_d2 = dist2[best_i, yy_i, xx_i]
            best_u = u[best_i, yy_i, xx_i]
            s_val = (best_i + best_u) / (n_pts - 1)
            dist = np.sqrt(best_d2)

            best_py = py[best_i, yy_i, xx_i]
            eff_dist = np.where((gy - best_py) >= 0.0, dist * 0.72, dist * 1.48)

            n_leaflets = 15.0 if scale > 0.75 else 9.0
            blade_wave = np.sin(s_val * n_leaflets * 2.0 * math.pi - dist * 0.90)
            w_env = max_hang * (np.sin(s_val * math.pi) ** 0.55) * (1.0 - 0.10 * s_val)
            leaflet_w = w_env * (0.42 + 0.58 * np.clip(blade_wave * 0.7 + 0.55, 0.0, 1.0))

            stem = dist <= (0.72 if scale > 0.75 else 0.45)
            leaf_on = (eff_dist <= leaflet_w) & (s_val > 0.02)
            on = stem | leaf_on
            if not np.any(on):
                continue

            if closest:
                # Completely black silhouette for the closest foreground coconut palms
                img[y0:y1, x0:x1][on] = 0.0
                continue

            F = self._frame_foliage[y0:y1, x0:x1][on]
            sun_backlit = self._frame_sun_backlit[y0:y1, x0:x1][on]
            tip_glow = np.clip(eff_dist[on] / max(0.6, max_hang), 0.0, 1.0)
            b = 0.15 + 0.42 * tip_glow + 0.36 * sun_backlit + 0.25 * (F - 0.4)
            col = ramp(b, leaf_lut)
            stem_core = stem[on] & (~leaf_on[on] | (dist[on] < 0.5))
            if np.any(stem_core):
                col[stem_core] = ramp(0.30 + 0.35 * sun_backlit[stem_core], TH.mid_trunk_lut)

            img[y0:y1, x0:x1][on] = np.clip(col, 0.0, 1.0)

    def _draw_motes(self, img: np.ndarray, w_ang: float, TH: TimeTheme) -> None:
        if TH.mote_alpha <= 0.05:
            return
        for i in range(44):
            seed = i * 1.73
            px = (12.0 + i * 4.3 + 9.0 * math.sin(w_ang + seed)) % W
            py = 38.0 + 48.0 * math.sin(seed * 2.1) + 4.5 * math.cos(w_ang + seed * 1.4)
            ix, iy = int(px), int(py)
            if 0 <= ix < W and 0 <= iy < H:
                pulse = max(0.0, math.sin(w_ang * 2.0 + seed * 3.0)) ** 1.4
                if pulse > 0.18:
                    is_white = (i % 3 != 0)
                    col = np.array([1.00, 1.00, 1.00], dtype=np.float32) if is_white else TH.mote_col
                    a = pulse * 0.92 * TH.mote_alpha
                    img[iy, ix] = np.clip(img[iy, ix] * (1.0 - 0.55 * a) + col * a, 0.0, 1.0)

    def _draw_atmosphere(
        self, img: np.ndarray, w_ang: float, wd: float, TH: TimeTheme, sun_x: float, sun_y: float
    ) -> None:
        # 1. Foreground beach sea-oat dune grass silhouettes (black to match foreground palms)
        grass_col = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        for tc in [6, 13, 21, 29, 37, 166, 174, 181, 192]:
            for blade_i in (-1, 0, 1):
                bx = tc + blade_i * 1.4
                h_b = 4 + ((tc * 3 + abs(blade_i) * 5) % 5)
                curve = blade_i * 1.3 + wd * 1.5
                for dy in range(h_b):
                    frac = dy / max(1, h_b)
                    px = int(round(bx + curve * (frac**1.35)))
                    py = H - 1 - dy
                    if 0 <= px < W and 0 <= py < H:
                        img[py, px] = grass_col

        # 2. Boardwalk beach tiki torches (evening & night)
        if TH.tiki_intensity > 0.55:
            pole_col = np.array([0.14, 0.08, 0.14], dtype=np.float32)
            for tx, ty in [(38, 92), (96, 86)]:
                for dy in range(5):
                    img[ty + dy, tx] = pole_col
                flick = (0.78 + 0.22 * math.sin(w_ang * 4.0 + tx)) * TH.tiki_intensity
                img[ty - 1, tx] = np.clip(
                    img[ty - 1, tx] * 0.2 + np.array([1.00, 0.80, 0.34], dtype=np.float32) * flick,
                    0.0,
                    1.0,
                )
                img[ty - 2, tx] = np.clip(
                    img[ty - 2, tx] * 0.3 + np.array([1.00, 0.44, 0.30], dtype=np.float32) * flick,
                    0.0,
                    1.0,
                )

        # 3. Distant silhouette seabirds gliding peacefully in closed smooth arcs
        bird_col = np.clip(TH.cloud_dark * 0.40, 0.02, 0.22)
        for b_idx in range(3):
            bx = 104.0 + b_idx * 13.0 + 14.0 * math.sin(w_ang + b_idx * 0.8)
            by = 28.0 + b_idx * 4.5 + 2.2 * math.cos(w_ang + b_idx * 1.1)
            flap = 1 if math.sin(w_ang * 4.0 + b_idx * 1.7) > 0 else -1
            ix, iy = int(round(bx)), int(round(by))
            for dx, dy in [(-2, flap), (-1, 0), (0, 0), (1, 0), (2, flap)]:
                px, py = ix + dx, iy + dy
                if 0 <= px < W and 0 <= py < H:
                    img[py, px] = bird_col


# ---------------------------------------------------------------------------
# Crisp dot-matrix / pixel-cell display utilities
# ---------------------------------------------------------------------------
def build_dot_matrix_mask(cell: int = CELL) -> np.ndarray:
    """Subtle luminous pixel-cell / LED matrix grid mask."""
    m = np.ones((cell, cell, 1), dtype=np.float32)
    if cell >= 4:
        m[-1, :, 0] = 0.56
        m[:, -1, 0] = 0.56
        m[-1, -1, 0] = 0.42
        m[0, 0, 0] = 0.92
        m[0, -2, 0] = 0.92
        m[-2, 0, 0] = 0.92
        m[-2, -2, 0] = 0.92
    return m


def apply_pixel_grid(img: np.ndarray, cell: int = CELL, show_grid: bool = True) -> np.ndarray:
    """Upscale (H, W, 3) float image by `cell` with optional dot-matrix mask."""
    up = np.repeat(np.repeat(img, cell, axis=0), cell, axis=1)
    if show_grid and cell >= 3:
        tile = build_dot_matrix_mask(cell)
        mask = np.tile(tile, (img.shape[0], img.shape[1], 1))
        up = up * mask
    return (np.clip(up, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Interactive Pygame Runner + Headless Preview / GIF Export
# ---------------------------------------------------------------------------
def export_gif(
    renderer: ViceCityRenderer,
    mode: str,
    cycle: bool,
    n_frames: int,
    duration: float,
    out_path: Path,
    show_grid: bool,
) -> None:
    from PIL import Image

    grid_mask = build_dot_matrix_mask(CELL) if (show_grid and CELL >= 3) else None
    if grid_mask is not None:
        full_mask = np.tile(grid_mask, (H, W, 1))
    else:
        full_mask = None

    frames = []
    t_start = time.perf_counter()
    for i in range(n_frames):
        t = (i / n_frames) * duration
        frame = renderer.render(t, mode=mode, cycle=cycle, loop_dur=duration)
        up = np.repeat(np.repeat(frame, CELL, axis=0), CELL, axis=1)
        if full_mask is not None:
            up = up * full_mask
        rgb = (np.clip(up, 0.0, 1.0) * 255.0).astype(np.uint8)
        # Fast adaptive palette quantization per frame for crisp GIF output
        frames.append(Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    total_s = time.perf_counter() - t_start
    # GIF delays are multiples of 10ms; 30ms -> ~33.3 FPS, 40ms -> 25.0 FPS
    frame_delay_ms = max(30, int(round(1000.0 * duration / n_frames / 10.0)) * 10)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_delay_ms,
        loop=0,
        optimize=False,
    )
    print(
        f"Saved GIF: {out_path} ({n_frames} frames @ {1000.0 / frame_delay_ms:.1f} FPS, "
        f"render+encode={total_s:.2f}s)"
    )


def run_headless(args: argparse.Namespace) -> None:
    from PIL import Image

    scene = ViceCityScene()
    renderer = ViceCityRenderer(scene)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    show_grid = not args.no_grid

    modes_to_save = list(MODES) if args.save_all else [args.mode]

    if args.save_frame is not None or args.save_all:
        t_val = 2.0 if args.save_frame is None else args.save_frame
        for m in modes_to_save:
            t0 = time.perf_counter()
            frame = renderer.render(t_val, mode=m, cycle=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rgb = apply_pixel_grid(frame, CELL, show_grid=show_grid)
            out_path = out_dir / f"vice_city_{m}.png"
            Image.fromarray(rgb).save(out_path)
            print(f"Saved {m:<7s}: {out_path} (render={dt_ms:.1f} ms, sparkles={renderer.last_sparkles})")

    if args.save_all_gifs:
        for m in MODES:
            export_gif(
                renderer,
                mode=m,
                cycle=False,
                n_frames=args.gif_frames,
                duration=args.gif_duration,
                out_path=out_dir / f"vice_city_{m}.gif",
                show_grid=show_grid,
            )
    elif args.save_gif:
        tag = "cycle" if args.cycle else args.mode
        export_gif(
            renderer,
            mode=args.mode,
            cycle=args.cycle,
            n_frames=args.gif_frames,
            duration=args.gif_duration,
            out_path=out_dir / f"vice_city_{tag}.gif",
            show_grid=show_grid,
        )


def run_interactive(args: argparse.Namespace) -> None:
    import pygame
    from PIL import Image

    pygame.init()
    win_w = W * CELL
    win_h = H * CELL + HUD_H
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("vice_city.py — Miami Pixel Art (Morning / Noon / Evening / Night)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)

    grid_overlay = pygame.Surface((win_w, H * CELL), pygame.SRCALPHA)
    grid_overlay.fill((0, 0, 0, 0))
    for gy in range(H):
        py = gy * CELL
        pygame.draw.line(grid_overlay, (0, 0, 0, 108), (0, py + CELL - 1), (win_w - 1, py + CELL - 1))
    for gx in range(W):
        px = gx * CELL
        pygame.draw.line(grid_overlay, (0, 0, 0, 108), (px + CELL - 1, 0), (px + CELL - 1, H * CELL - 1))

    small_surf = pygame.Surface((W, H))
    scaled_surf = pygame.Surface((win_w, H * CELL))

    scene = ViceCityScene()
    renderer = ViceCityRenderer(scene)

    mode = args.mode
    cycle = args.cycle
    paused = False
    show_grid = not args.no_grid
    show_hud = True
    sim_t = 0.0
    last_time = time.perf_counter()
    running = True

    while running:
        now = time.perf_counter()
        dt = min(0.1, now - last_time)
        last_time = now
        if not paused:
            sim_t += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_g:
                    show_grid = not show_grid
                elif event.key == pygame.K_h:
                    show_hud = not show_hud
                elif event.key == pygame.K_c:
                    cycle = not cycle
                elif event.key == pygame.K_1:
                    mode, cycle = "morning", False
                elif event.key == pygame.K_2:
                    mode, cycle = "noon", False
                elif event.key == pygame.K_3:
                    mode, cycle = "evening", False
                elif event.key == pygame.K_4:
                    mode, cycle = "night", False
                elif event.key == pygame.K_s:
                    frame = renderer.render(sim_t, mode=mode, cycle=cycle)
                    rgb = apply_pixel_grid(frame, CELL, show_grid=show_grid)
                    out_p = Path(f"vice_city_{mode}_{int(sim_t * 10)}.png")
                    Image.fromarray(rgb).save(out_p)
                    print(f"Saved snapshot to {out_p}")

        frame = renderer.render(sim_t, mode=mode, cycle=cycle)
        u8 = (frame * 255.0).astype(np.uint8)
        pygame.surfarray.blit_array(small_surf, u8.transpose(1, 0, 2))
        pygame.transform.scale(small_surf, (win_w, H * CELL), scaled_surf)
        screen.blit(scaled_surf, (0, 0))
        if show_grid:
            screen.blit(grid_overlay, (0, 0))

        hud_rect = pygame.Rect(0, H * CELL, win_w, HUD_H)
        pygame.draw.rect(screen, (10, 8, 18), hud_rect)
        if show_hud:
            fps = clock.get_fps()
            status = "paused" if paused else "running"
            phase_lbl = f"{renderer.last_mode}" + (" (auto)" if cycle else "")
            left_txt = (
                f"{phase_lbl:<14s}   sparkles {renderer.last_sparkles:<3d}   "
                f"breeze {renderer.last_wind_deg:+.1f}°   [1-4:time  C:cycle]"
            )
            right_txt = f"vice_city.py  • {status} · {fps:4.1f} fps"
            s_left = font.render(left_txt, True, (226, 200, 232))
            s_right = font.render(right_txt, True, (118, 228, 245))
            screen.blit(s_left, (12, H * CELL + 4))
            screen.blit(s_right, (win_w - s_right.get_width() - 12, H * CELL + 4))

        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vice City peaceful pixel-art animation")
    p.add_argument("--mode", choices=MODES, default="evening", help="Time of day (morning, noon, evening, night)")
    p.add_argument("--cycle", action="store_true", help="Smoothly cycle through all 4 times of day")
    p.add_argument("--fps", type=int, default=30, help="Target frame rate (default: 30)")
    p.add_argument("--no-grid", action="store_true", help="Disable dot-matrix pixel grid")
    p.add_argument("--save-frame", type=float, default=None, help="Headless: render single frame at time t (seconds)")
    p.add_argument("--save-all", action="store_true", help="Headless: render PNG frames for all 4 times of day")
    p.add_argument("--save-gif", action="store_true", help="Headless: render looping animated GIF")
    p.add_argument("--save-all-gifs", action="store_true", help="Headless: render 4 separate smooth looping GIFs")
    p.add_argument("--gif-frames", type=int, default=120, help="Number of frames per GIF (default: 120 = 30fps x 4s)")
    p.add_argument("--gif-duration", type=float, default=4.0, help="Loop duration in seconds per GIF (default: 4.0)")
    p.add_argument("--out-dir", type=str, default="renders", help="Output directory for exported PNG/GIF")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.save_frame is not None or args.save_all or args.save_gif or args.save_all_gifs:
        run_headless(args)
    else:
        run_interactive(args)


if __name__ == "__main__":
    main()
