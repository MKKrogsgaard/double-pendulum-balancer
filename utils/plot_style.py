"""
Standardized scientific plot style for the project. Importing this module applies the style. Example:

    import matplotlib.pyplot as plt
    from utils import plot_style as ps

    fig, ax = plt.subplots(figsize=ps.figsize("single"))
    ax.plot(t, E)
    ax.set_xlabel(r"$t$ [s]")
    ps.savefig(fig, "energy_conservation_test")   # -> plots/*.pdf and *.png

Call 'ps.use_style(...)' again to change style or turn LaTeX on/off, e.g.
'ps.use_style(context="notebook")' for larger fonts on screen.

LaTeX: text is rendered with real LaTeX when 'latex' and 'dvipng' are found on
PATH; otherwise it falls back to matplotlib's mathtext (cm).
"""

import os
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import scienceplots  # Registers the scienceplots styles with matplotlib
from cycler import cycler

REPO_ROOT = Path(__file__).resolve().parents[1]
PLOT_DIR = REPO_ROOT / "plots"

GOLDEN = (5**0.5 - 1) / 2  # height / width ≈ 0.618

# Figure widths in inches. "single"/"double" match a two-column paper layout
WIDTHS = {"single": 3.5, "double": 7.0, "notebook": 6.0}

# Scienceplots palettes
SCIENCE_PALETTES = ("bright", "vibrant", "muted", "high-contrast", "high-vis", "std-colors", "light", "retro", "discrete-rainbow")
CUSTOM_PALETTES = {
    "okabe-ito": ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
                  "#0072B2", "#D55E00", "#CC79A7", "#000000"]
}
PALETTES = SCIENCE_PALETTES + tuple(CUSTOM_PALETTES)


def is_latex_available():
    """Checks if matplotlib can render text with a system LaTeX install."""
    env = os.environ.get("PLOT_LATEX")
    if env is not None:
        return env.strip().lower() not in ("0", "false", "no", "")
    return shutil.which("latex") is not None and shutil.which("dvipng") is not None


def use_style(latex: bool | None = None, context: str = "notebook", palette: str = "bright"):
    """
    Apply a given project style.

    latex   : True/False, decides whether to use LaTeX for rendering; Use None for auto-detect.
    context : 'paper' (small, print-sized fonts) or 'notebook' (larger, for screens/slides).
    palette : Chosen color palette.
    """
    if context not in ("paper", "notebook"):
        raise ValueError(f"context must be 'paper' or 'notebook', got {context!r}")
    if palette not in PALETTES:
        raise ValueError(f"palette must be one of {PALETTES}, got {palette!r}")
    if latex is None:
        latex = is_latex_available()

    styles = ["science"]
    if context == "notebook":
        styles.append("notebook")
    if not latex:
        styles.append("no-latex")
    if palette in SCIENCE_PALETTES: # If the selected color palette is included in scienceplots, we add it here
        styles.append(palette)

    plt.style.use("default") # Reset so repeated calls don't stack settings!
    plt.style.use(styles)

    mpl.rcParams.update({
        "mathtext.fontset": "cm", # Used as a fallback for no LaTex
        "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
        "axes.formatter.use_mathtext": True,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.constrained_layout.use": True,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "grid.alpha": 0.3
    })
    if palette in CUSTOM_PALETTES: # If the palette is one of the custom palettes, we set the color cycle to it manually
        mpl.rcParams["axes.prop_cycle"] = cycler(color=CUSTOM_PALETTES[palette])


def figsize(width: str | float = "single", aspect: float = GOLDEN,
            nrows: int = 1, ncols: int = 1) -> tuple[float, float]:
    """
    Figure size (w, h) in inches.

    width  : a key of WIDTHS or a number of inches.
    aspect : height/width of each subplot (default: golden ratio).
    nrows, ncols : subplot grid, so panel shapes stay consistent.
    """
    w = WIDTHS[width] if isinstance(width, str) else float(width)
    h = w * aspect * nrows / ncols
    return (w, h)


def savefig(fig, name: str, formats=("pdf", "png"), directory: Path | str = PLOT_DIR):
    """
    Save 'fig' as plots/<name>.<fmt> for each format; returns the paths the figure was saved to.

    'name' may contain subfolders, e.g. "m1/energy_drift".
    """
    directory = Path(directory)
    paths = []
    for fmt in formats:
        path = directory / f"{name}.{fmt}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        paths.append(path)
    return paths


use_style()
