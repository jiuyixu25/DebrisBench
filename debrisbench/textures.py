"""Procedural grayscale surface textures, generated in memory.

They only modulate brightness, the hue of an object comes from its color. Planners do not
use color and material recognition is evaluated on photographs, so the textures only make
images and videos easier to read.
"""

from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
from PIL import Image


def _fractal(rng: np.random.Generator, size: int, octaves: tuple[int, ...], stretch: tuple[int, int] = (1, 1)) -> np.ndarray:
    """Sum of smoothed random grids at several scales, normalized to 0..1."""
    out = np.zeros((size, size))
    for k, cells in enumerate(octaves):
        grid = rng.random((max(cells // stretch[0], 2), max(cells // stretch[1], 2)))
        img = Image.fromarray((grid * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
        out += np.asarray(img, dtype=float) / 255.0 / (k + 1)
    out -= out.min()
    return out / max(out.max(), 1e-9)


@lru_cache(maxsize=None)
def texture_png(kind: str, size: int = 256) -> bytes:
    """PNG bytes of a tileable-looking brightness texture of the given kind."""
    rng = np.random.default_rng(_SEEDS[kind])
    if kind == "rough":  # fractured mineral surface with dark and light specks
        base = 0.80 + 0.20 * _fractal(rng, size, (6, 24, 96))
        specks = rng.random((size, size))
        base[specks > 0.985] *= 0.72
        base[specks < 0.012] = np.minimum(base[specks < 0.012] * 1.15, 1.0)
    elif kind == "grain":  # sawn timber: streaks along one axis
        base = 0.78 + 0.22 * _fractal(rng, size, (8, 48, 128), stretch=(1, 12))
    elif kind == "floor":  # trowelled concrete slab
        base = 0.86 + 0.14 * _fractal(rng, size, (3, 10, 40, 120))
    else:  # smooth: metal, plastic, glazed tile
        base = 0.93 + 0.07 * _fractal(rng, size, (4, 32))
    if kind == "floor":  # mirror the tile so that it repeats without seams
        base = np.block([[base, base[:, ::-1]], [base[::-1], base[::-1, ::-1]]])
    img = (np.clip(base, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.stack([img] * 3, axis=-1)).save(buf, format="PNG")
    return buf.getvalue()


_SEEDS = {"rough": 11, "grain": 12, "floor": 13, "smooth": 14}

# Texture kind per material class.
SURFACE = {"concrete": "rough", "brick": "rough", "wood": "grain", "metal": "smooth", "plastic": "smooth", "tile": "smooth"}


def texture_assets() -> dict[str, bytes]:
    """File-name to PNG-bytes mapping for `mujoco.MjModel.from_xml_string(xml, assets)`."""
    return {f"tex_{k}.png": texture_png(k) for k in _SEEDS}
