"""Measured colour checks for the agent palette (analysis/plots.py): colour distance in OKLab,
the same distance under simulated colour-vision deficiency, and greyscale lightness. NumPy only.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Used by tests/test_analysis_palette.py, so "colour-blind safe" and "greyscale safe" are numbers,
not impressions:
  - OKLab (Ottosson 2020): a perceptual colour space; Delta E = 100 x Euclidean distance, so
    ~15 is clearly different side by side and < ~8 is hard to tell apart.
  - CVD simulation: Machado, Oliveira and Fernandes (2009) matrices at severity 1.0 (full
    protanopia / deuteranopia / tritanopia), applied in linear RGB.
  - Greyscale: the luminance a printer or projector in greyscale would show (WCAG relative
    luminance Y, reported as the OKLab-like lightness Y^(1/3) so equal steps look equal).
"""

import numpy as np
from matplotlib.colors import to_rgb

# Machado et al. 2009, severity 1.0, linear RGB -> linear RGB.
CVD_MATRICES = {
    "protan": np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779],
                        [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}


def _linear(rgb):
    """sRGB (0-1) -> linear RGB."""
    c = np.asarray(rgb, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(color, cvd=None):
    """OKLab (L, a, b) of a Matplotlib colour, optionally as seen with a CVD type."""
    lin = _linear(to_rgb(color))
    if cvd is not None:
        lin = np.clip(CVD_MATRICES[cvd] @ lin, 0.0, 1.0)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return m2 @ np.cbrt(m1 @ lin)


def delta_e(c1, c2, cvd=None):
    """Colour distance x 100 in OKLab (normal vision, or as seen with `cvd`)."""
    return float(100 * np.linalg.norm(oklab(c1, cvd) - oklab(c2, cvd)))


def grey_lightness(color):
    """0 (black) to 100 (white): how light the colour prints in greyscale."""
    r, g, b = _linear(to_rgb(color))
    return float(100 * np.cbrt(0.2126 * r + 0.7152 * g + 0.0722 * b))


def min_pair(colors, measure):
    """(smallest value of measure(a, b) over all pairs, that pair)."""
    best = (float("inf"), None)
    for i, a in enumerate(colors):
        for b in colors[i + 1:]:
            v = measure(a, b)
            if v < best[0]:
                best = (v, (a, b))
    return best
